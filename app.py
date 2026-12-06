import json
from urllib.parse import urlencode

import streamlit as st

from search import DATA, MODES, ROOT, SearchEngine, terms


EXAMPLES = (
    "Physical activity and memory",
    "Population growth and urban expansion",
    "Open access and citation counts",
)
RESULTS = ROOT / "results"

STYLE = """
<style>
[data-testid="stAppViewContainer"] { background: #f6f7f3; }
[data-testid="stHeader"] { background: #f6f7f3; }
[data-testid="stMainBlockContainer"] { max-width: 62rem; padding-top: 3rem; }
[data-testid="stHeading"] h1 {
    font-family: Georgia, serif; font-weight: 500; font-size: clamp(2.6rem, 7vw, 4.4rem);
    letter-spacing: -.05em; color: #17241f; margin-bottom: .15em;
}
[data-testid="stVerticalBlockBorderWrapper"] { background: #ffffff; border-radius: 12px; }
[data-testid="stMarkdownContainer"] h3 { font-family: Georgia, serif; color: #17241f; }
[data-testid="stText"] { white-space: pre-wrap; overflow-wrap: anywhere; }
</style>
"""


@st.cache_resource
def shared_engine(index_timestamp):
    return SearchEngine()


def pick_query(query):
    st.session_state.query_input = query
    st.session_state.query = query


def submit_query():
    st.session_state.query = st.session_state.query_input.strip()


def excerpt(text, limit=310):
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", maxsplit=1)[0].rstrip(",.:;") + "…"


def show_paper(paper):
    with st.container(border=True):
        st.subheader(paper.title)
        if paper.abstract:
            st.text(excerpt(paper.abstract))
            if len(paper.abstract) > 310:
                with st.expander("Read abstract"):
                    st.text(paper.abstract)
        st.link_button(
            "Find article on PubMed ↗",
            "https://pubmed.ncbi.nlm.nih.gov/?" + urlencode({"term": paper.title}),
        )


def show_search(engine):
    st.session_state.setdefault("query", "")
    with st.form("search", border=False):
        search, action = st.columns([5, 1], vertical_alignment="bottom")
        with search:
            st.text_input("Search articles", key="query_input", max_chars=500, placeholder="Enter a research question or a few keywords")
        with action:
            st.form_submit_button("Search", type="primary", width="stretch", on_click=submit_query)

    with st.container(horizontal=True, gap="small"):
        for sample in EXAMPLES:
            st.button(sample, on_click=pick_query, args=(sample,))

    mode = st.radio(
        "Search method", list(MODES), format_func=MODES.get, horizontal=True, index=2
    )
    query = st.session_state.query
    if not query:
        return
    if not terms(query):
        st.warning("Enter a word or phrase to search.")
        return
    results = engine.rank(query, mode)
    if not results:
        st.info("No matching papers. Try fewer keywords or switch to Semantic.")
        return

    st.markdown(f"**{len(results)} results** · {MODES[mode]} search")
    for index, _ in results:
        show_paper(engine.papers[index])


def show_benchmark():
    report_path = RESULTS / "benchmark.json"
    if not report_path.is_file():
        st.info("Run `python evaluate.py` to benchmark the search methods.")
        return
    report = json.loads(report_path.read_text(encoding="utf-8"))
    st.subheader("Retrieval benchmark")
    st.write(f"{report['queries']:,} official SciFact test queries across {report['documents']:,} articles.")
    st.dataframe(
        [
            {
                "Method": MODES[method],
                "nDCG@10": f"{metrics['ndcg']:.3f}",
                "Recall@10": f"{metrics['recall']:.3f}",
                "MRR@10": f"{metrics['mrr']:.3f}",
                "Median query": f"{metrics['median_ms']:.1f} ms",
                "p95 query": f"{metrics['p95_ms']:.1f} ms",
            }
            for method, metrics in report["methods"].items()
        ],
        hide_index=True,
        width="stretch",
    )
    chart = RESULTS / "benchmark.png"
    if chart.is_file():
        st.image(str(chart), width="stretch")
    st.caption("Query times include ranking and exclude application rendering. The benchmark ran locally on CPU.")


def main():
    st.set_page_config(
        page_title="Paper Search", page_icon="📚", layout="wide",
    )
    st.markdown(STYLE, unsafe_allow_html=True)
    st.title("Paper Search")
    index = DATA / "embeddings.npz"
    if not index.is_file():
        st.info("Build the local search index with `python prepare.py`.")
        return
    engine = shared_engine(index.stat().st_mtime_ns)
    st.caption(f"Search {len(engine.papers):,} scientific abstracts from the SciFact collection.")
    search, benchmark = st.tabs(["Search papers", "Benchmark"])
    with search:
        show_search(engine)
    with benchmark:
        show_benchmark()


if __name__ == "__main__":
    main()

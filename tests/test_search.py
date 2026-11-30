from flutter_docs_rag.db import Hit
from flutter_docs_rag.search import rrf_fuse


def hit(cid: str) -> Hit:
    return Hit(chunk_id=cid, url=f"u/{cid}", title="t", heading_path=["t"], content="c")


def test_rrf_rewards_agreement_between_retrievers():
    vector = [hit("a"), hit("b"), hit("c")]
    text = [hit("c"), hit("d"), hit("a")]
    fused = rrf_fuse([vector, text])
    ids = [h.chunk_id for h in fused]
    # a is 1st and 3rd, c is 3rd and 1st: tied at the top, both above single-list docs.
    assert set(ids[:2]) == {"a", "c"}
    assert set(ids[2:]) == {"b", "d"}
    assert fused[0].score == fused[1].score > fused[2].score


def test_rrf_handles_empty_and_single_ranking():
    assert rrf_fuse([[], []]) == []
    fused = rrf_fuse([[hit("x"), hit("y")]])
    assert [h.chunk_id for h in fused] == ["x", "y"]
    assert abs(fused[0].score - 1 / 61) < 1e-12

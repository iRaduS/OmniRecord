"""Instagram through a scraping service, with a fake Apify and invented comments."""

import logging

import pytest

from analyzer.ingestion.errors import IngestionError
from analyzer.ingestion.scrapers.collecting import Collected, collect
from tests.scrapers.conftest import NOW, FakeApify, make_settings

LINK = "https://www.instagram.com/antonia/"


def run(apify: FakeApify, link: str = LINK, **values) -> Collected:
    settings = make_settings(
        **{"instagram_source": "apify", "apify_token": "apify-token", **values}
    )
    return collect("abc123", "Antonia", "instagram", link, settings, transport=apify, now=NOW)


def test_full_run(apify: FakeApify) -> None:
    output = run(apify)
    assert (output.platform, output.via, output.status) == ("instagram", "scraper", "done")
    assert [(c.handle, c.subscribers) for c in output.channels] == [("@antonia", 200000)]
    # The most discussed first. The post made with somebody else is left out.
    assert [(p.id, p.url, p.likes) for p in output.posts] == [
        ("ig_502", "https://www.instagram.com/p/Abc2/", None),
        ("ig_501", "https://www.instagram.com/p/Abc1/", None),
    ]
    assert output.stats.dropped.artist_own == 2
    assert output.stats.fans > 10


def test_few_comments_from_many_posts(apify: FakeApify) -> None:
    run(apify, instagram_max_comments=8)
    names = [name for name, _, _ in apify.tasks]
    assert names == [
        "apify~instagram-scraper",
        "apify~instagram-post-scraper",
        "apify~instagram-comment-scraper",
    ]
    task = apify.tasks[2][1]
    assert (len(task["directUrls"]), task["resultsLimit"]) == (2, 4)
    assert task["includeNestedComments"] is False
    assert len(apify.deleted) == 9  # everything these three runs left behind


def test_no_personal_data_in_the_output(apify: FakeApify, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    published = run(apify).model_dump_json() + "".join(str(vars(r)) for r in caplog.records)
    for leak in ("fan-name", "UCfan", "face.jpg", "Jane", "best.friend", "apify-token"):
        assert leak not in published
    assert "times! @user" in published


@pytest.mark.parametrize("link", [LINK, "@antonia", "antonia", f"{LINK}?hl=en"])
def test_links_people_paste(link: str, apify: FakeApify) -> None:
    assert run(apify, link).channels[0].handle == "@antonia"


@pytest.mark.parametrize("name", ["nobody", "private"])
def test_an_account_we_cannot_read(name: str, apify: FakeApify) -> None:
    with pytest.raises(IngestionError) as caught:
        run(apify, f"https://www.instagram.com/{name}/")
    assert (caught.value.code, caught.value.retryable) == ("channel_not_found", False)
    assert "Instagram" in caught.value.message


def test_an_account_without_posts_has_no_fans(apify: FakeApify) -> None:
    output = run(apify, "https://www.instagram.com/empty/")
    assert (output.posts, output.fans) == ([], [])
    assert len(apify.tasks) == 2  # nothing to ask comments for

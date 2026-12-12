"""Counts the YouTube Data API quota units one run uses."""

# Daily units come out of a budget of 10,000. Searches have their own: 100 calls a day, whatever
# they return.
UNIT_COSTS = {"channels": 1, "playlistItems": 1, "videos": 1, "commentThreads": 1}
SEARCH = "search"


class QuotaTracker:
    """Every request counts, retries and failures included, as YouTube charges for those too."""

    def __init__(self) -> None:
        self.used = 0
        self.searches = 0

    def record(self, resource: str) -> None:
        if resource == SEARCH:
            self.searches += 1
        else:
            self.used += UNIT_COSTS[resource]

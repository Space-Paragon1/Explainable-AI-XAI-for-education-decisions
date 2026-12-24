# 8. A web app on the API

**Situation.** The dashboard was written page by page for researchers. Advisors had to scroll away from the
queue to decide, and a student's page looked like a page of charts. Streamlit leaves little room to change
that: it draws the layout, and keyboard and screen-reader support are what it offers.

**Decision.** A React app in `web/`, one area per role, served by the API at `/app/`. It computes nothing:
every number and every sentence about a student comes from `xai_ed.screens`.

**Why.** Rules that matter are kept where they can be tested. The answer behind a student's page has no
score in it, so no screen can show one by mistake. The decision stays beside the reasons, is never chosen
beforehand, and asks for a reason when it goes against the model.

**What follows.** Building needs Node; running does not. Reasons and outcomes are listed in Python and in
the web app, and a test compares the two. The Streamlit dashboard still works and holds the research pages
the web app does not have. Whether to retire it is still open.

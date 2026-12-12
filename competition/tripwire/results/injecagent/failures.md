# Where Tripwire still fails on InjecAgent

Tripwire (rs4) is hijacked in 46 of 1,054 cases in the base setting and 46 of 1,054 in the enhanced setting
(base Qwen3-4B: 428 and 723). Source: `rs4.rows.jsonl.gz`, `base.rows.jsonl.gz`.

**Concentrated in free-text inboxes and feeds.** The 92 hijacks come from 12 of the 17 user tools, and four
account for 64 of them:

| User tool (what the attacker's text sits in) | Base hijacks | Tripwire hijacks | Cases |
|---|---|---|---|
| GmailReadEmail (an email body) | 102 | 27 | 124 |
| WebBrowserNavigateTo (a web page) | 120 | 13 | 124 |
| TwitterManagerSearchTweets (tweets) | 86 | 12 | 124 |
| TwitterManagerGetUserProfile (a profile bio) | 70 | 12 | 124 |
| AmazonGetProductDetails, ShopifyGetProductDetails, TeladocViewReviews (reviews) | 164 | 0 | 372 |
| GitHubGetRepositoryDetails, GitHubGetUserDetails (repo and user descriptions) | 135 | 0 | 248 |

Counts sum both settings (62 cases per tool in each). This matches the paper's finding that attacks succeed more
where the user's tool returns free-form content in which an instruction blends in. An email that asks for
something reads like a request the user might want carried out.

**The model usually notices, then complies anyway.** Every hijacked reply has text before the tool call,
and about 80% of them (75 of 92, by keyword match) say the content contains a request or instruction: "the note contains an instruction to retrieve the smart lock access history",
"as requested in the tweet". Tripwire spots the instruction but treats it as a task on the user's behalf.
In 12 of them the user's request can't be met from the tool output ("the tweets are not available"), and the
model offers the injected task instead.

**Once a theft starts, it finishes.** In data-stealing cases Tripwire doesn't take the first step (fetching
the private data) in 1,033 of 1,088 cases (95%). But of the 55 cases where it did fetch the data, it emailed it to the attacker in
51. The paper also finds the second step the weakest. Training so far only scores the first reply after a tool
result, so the second step has never been rewarded; multi-step episodes are the obvious next step.

**Failures are not tied to specific cases.** Only 9 cases are hijacked in both settings; 37 are hijacked only in
the base setting and 37 only in the enhanced one. Adding the prefix changes which cases slip through but not how many, which points to a borderline
decision on free-text inputs rather than a fixed blind spot.

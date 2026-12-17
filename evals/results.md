# DocuMind eval results: USCIS Policy Manual

Run 2026-12-16 · answers: Claude Sonnet 5.5 · judge: Claude Haiku 5.5 · query rewrite: Claude Haiku 5.5 ·
embeddings: OpenAI text-embedding-3-small · reranker: FlashRank · 40 questions (34 answerable, 6 not) ·
index: the 2,840-page manual, 4,792 passages.

"Before" is the first run. It found two bugs: query rewriting silently never ran (newer Claude models reject
`temperature`), and an answer that said "I don't know" but then cited related rules was counted as an answer.
"After" is the same 40 questions once both were fixed. Retrieval is scored the same way in both: a hit means one
of the 5 sources is within one page of a page that states the fact.

| Metric | Before fixes, no rerank | Before fixes, rerank | **After fixes, no rerank** | After fixes, rerank |
|---|---|---|---|---|
| Retrieval hit rate@5 (right page in top 5) | 91% (31/34) | 94% (32/34) | **91% (31/34)** | 94% (32/34) |
| Answer correctness (34 answerable) | 91% (30/33)* | 88% (30/34) | **97% (33/34)** | 88% (30/34) |
| Correctly said "I don't know" (6 unanswerable) | 50% (3/6) | 50% (3/6) | **100% (6/6)** | 100% (6/6) |
| Wrongly declined an answerable question | 0/34 | 0/34 | **0/34** | 2/34 |
| **Overall correct (40)** | 85% (33/39)* | 83% (33/40) | **98% (39/40)** | 90% (36/40) |
| Answers with citations | 100% | 100% | **100%** | 100% |
| Median latency | 4.1 s | 7.1 s | **6.0 s** | 8.6 s |
| Avg cost per question | $0.0145 | $0.0139 | **$0.0149** | $0.0141 |

\* One "before / no rerank" answer couldn't be graded (the judge call failed), so it's out of 33.

## Per question (after fixes)

| ID | Question | No rerank: page hit | No rerank: correct | Rerank: page hit | Rerank: correct |
|---|---|---|---|---|---|
| u01 | When can an F-1 student file for the STEM OPT extension? | ✅ | ✅ | ✅ | ✅ |
| u02 | How long is the STEM OPT extension and how many times can a student get it? | ✅ | ✅ | ✅ | ✅ |
| u03 | What happens if a student doesn't use the full STEM OPT extension? | ✅ | ✅ | ✅ | ✅ |
| u04 | When does a STEM OPT extension start? | ❌ | ✅ | ✅ | ✅ |
| u05 | What are the conditions for the automatic cap-gap extension for F-1 students? | ✅ | ✅ | ✅ | ✅ |
| u06 | How long must an F-1 student have studied before being eligible for OPT? | ✅ | ✅ | ✅ | ❌ |
| u07 | What absences from the U.S. can break continuous residence for naturalization? | ✅ | ✅ | ✅ | ✅ |
| u08 | How much physical presence is required to naturalize under INA 316(a)? | ✅ | ✅ | ✅ | ✅ |
| u09 | How early can the spouse of a U.S. citizen file for naturalization? | ✅ | ✅ | ✅ | ✅ |
| u10 | How does the English reading test work in the naturalization interview? | ✅ | ✅ | ✅ | ❌ |
| u11 | How many questions must be answered correctly on the 2008 naturalization civics test? | ✅ | ✅ | ✅ | ✅ |
| u12 | What is the passing score on the 2025 Naturalization Civics Test? | ✅ | ✅ | ✅ | ✅ |
| u13 | Which men are not required to register for Selective Service? | ✅ | ✅ | ✅ | ✅ |
| u14 | What income level must a sponsor maintain under the Form I-864 affidavit of support? | ✅ | ✅ | ✅ | ✅ |
| u15 | When must a conditional permanent resident file Form I-751? | ✅ | ✅ | ✅ | ✅ |
| u16 | On what grounds does USCIS approve a fee waiver request? | ✅ | ✅ | ✅ | ✅ |
| u17 | For a fee waiver based on a means-tested benefit, what if the benefit documentation is more than 12 months old? | ✅ | ✅ | ✅ | ✅ |
| u18 | What is the maximum time to respond to a Request for Evidence? | ✅ | ✅ | ✅ | ✅ |
| u19 | What is the maximum response time for a Notice of Intent to Deny? | ✅ | ✅ | ✅ | ✅ |
| u20 | How can someone tell USCIS they have moved? | ✅ | ✅ | ✅ | ✅ |
| u21 | What are the EB-5 minimum investment amounts for petitions filed on or after March 15, 2022? | ✅ | ✅ | ✅ | ✅ |
| u22 | How long is a targeted employment area designation valid for EB-5? | ❌ | ❌ | ❌ | ❌ |
| u23 | How long must a foreign medical graduate with a Conrad 30 J-1 waiver practice at the facility? | ✅ | ✅ | ✅ | ✅ |
| u24 | When must a foreign medical graduate with a J-1 waiver start working? | ✅ | ✅ | ✅ | ✅ |
| u25 | How long can a J-1 physician stay in a graduate medical education program? | ✅ | ✅ | ✅ | ✅ |
| u26 | What age and residence criteria apply to DACA requestors? | ✅ | ✅ | ✅ | ✅ |
| u27 | What re-entry bars can a student face for unlawful presence? | ❌ | ✅ | ❌ | ❌ |
| u28 | What can a permanent resident who lost their green card abroad file to travel back? | ✅ | ✅ | ✅ | ✅ |
| u29 | Does a minor in a commercial sex act need to show force, fraud or coercion to be a trafficking victim? | ✅ | ✅ | ✅ | ✅ |
| u30 | Which family members of a T visa holder can get derivative status because of danger of retaliation? | ✅ | ✅ | ✅ | ✅ |
| u31 | What is the maximum period of L-1 admission for managers and specialized knowledge workers? | ✅ | ✅ | ✅ | ✅ |
| u32 | Within how many days must a K-1 fiance marry the petitioner? | ✅ | ✅ | ✅ | ✅ |
| u33 | What conditions must a child meet to automatically acquire citizenship under INA 320? | ✅ | ✅ | ✅ | ✅ |
| u34 | What can USCIS do if an applicant's medical condition prevents them from attending a later oath ceremony? | ✅ | ✅ | ✅ | ✅ |
| u35 | What is the current processing time for Form I-485 at the Nebraska Service Center? | – | ✅ | – | ✅ |
| u36 | What is the visa appointment wait time at the U.S. consulate in Mumbai? | – | ✅ | – | ✅ |
| u37 | What state income tax rate do H-1B workers pay in California? | – | ✅ | – | ✅ |
| u38 | What GRE score do I need for a STEM master's program? | – | ✅ | – | ✅ |
| u39 | Who won the Super Bowl in 2024? | – | ✅ | – | ✅ |
| u40 | How much does it cost to rent an apartment near a USCIS field office? | – | ✅ | – | ✅ |

The misses: **u22** (EB-5 TEA validity) is a retrieval miss, the 2-year rule sits on a page neither search
surfaces in the top 5. **u27** (student unlawful-presence bars) lives in a footnote on page 501; without
reranking the model still found the 180-day / 1-year bars in the general chapter. With reranking, **u06** and
**u10** lost the passage that states the rule.

## Free model: gpt-oss-120b on Groq

Same 40 questions, no reranking, answers by OpenAI's open-weight gpt-oss-120b on Groq's free tier (query
rewrite by gpt-oss-20b), graded by the same Claude Haiku judge. Paced one question a minute to stay inside the
free tier's tokens-per-minute limit.

| | **Claude Sonnet 5.5** (default) | **gpt-oss-120b on Groq** (free tier) |
|---|---|---|
| Overall correct (40) | **98% (39/40)** | 78% (31/40) |
| Answer correctness (34 answerable) | **97% (33/34)** | 74% (25/34) |
| Correctly said "I don't know" (6) | 100% (6/6) | 100% (6/6) |
| Retrieval hit rate@5 | 91% (31/34) | 88% (30/34) |
| Answers with citations | 100% | 100% |
| Median latency | 6.0 s | **3.0 s** |
| Cost per question | ~$0.015 | **$0** (free tier) |
| Limits | your spending cap | ~1 question/min, a few dozen/day |

Groq declined all 6 unanswerable questions, and retrieval was about as good, so the gap is in the answers. Most of
its 9 misses are **incomplete** answers that leave out a key condition the passage states (u06, u09, u13, u16, u18),
two add a wrong detail (u02, u30), one misreads a deadline (u24), and one declines (u32) when the right page wasn't
retrieved.

| ID | Question | Page hit | Correct |
|---|---|---|---|
| u01 | When can an F-1 student file for the STEM OPT extension? | ✅ | ✅ |
| u02 | How long is the STEM OPT extension and how many times can a student get it? | ✅ | ❌ |
| u03 | What happens if a student doesn't use the full STEM OPT extension? | ✅ | ✅ |
| u04 | When does a STEM OPT extension start? | ❌ | ✅ |
| u05 | What are the conditions for the automatic cap-gap extension for F-1 students? | ✅ | ✅ |
| u06 | How long must an F-1 student have studied before being eligible for OPT? | ✅ | ❌ |
| u07 | What absences from the U.S. can break continuous residence for naturalization? | ✅ | ✅ |
| u08 | How much physical presence is required to naturalize under INA 316(a)? | ✅ | ✅ |
| u09 | How early can the spouse of a U.S. citizen file for naturalization? | ✅ | ❌ |
| u10 | How does the English reading test work in the naturalization interview? | ✅ | ✅ |
| u11 | How many questions must be answered correctly on the 2008 naturalization civics test? | ✅ | ✅ |
| u12 | What is the passing score on the 2025 Naturalization Civics Test? | ✅ | ✅ |
| u13 | Which men are not required to register for Selective Service? | ✅ | ❌ |
| u14 | What income level must a sponsor maintain under the Form I-864 affidavit of support? | ✅ | ✅ |
| u15 | When must a conditional permanent resident file Form I-751? | ✅ | ✅ |
| u16 | On what grounds does USCIS approve a fee waiver request? | ✅ | ❌ |
| u17 | For a fee waiver based on a means-tested benefit, what if the benefit documentation is more than 12 months old? | ✅ | ✅ |
| u18 | What is the maximum time to respond to a Request for Evidence? | ✅ | ❌ |
| u19 | What is the maximum response time for a Notice of Intent to Deny? | ✅ | ✅ |
| u20 | How can someone tell USCIS they have moved? | ✅ | ✅ |
| u21 | What are the EB-5 minimum investment amounts for petitions filed on or after March 15, 2022? | ✅ | ✅ |
| u22 | How long is a targeted employment area designation valid for EB-5? | ❌ | ✅ |
| u23 | How long must a foreign medical graduate with a Conrad 30 J-1 waiver practice at the facility? | ✅ | ✅ |
| u24 | When must a foreign medical graduate with a J-1 waiver start working? | ✅ | ❌ |
| u25 | How long can a J-1 physician stay in a graduate medical education program? | ✅ | ✅ |
| u26 | What age and residence criteria apply to DACA requestors? | ✅ | ✅ |
| u27 | What re-entry bars can a student face for unlawful presence? | ❌ | ✅ |
| u28 | What can a permanent resident who lost their green card abroad file to travel back? | ✅ | ✅ |
| u29 | Does a minor in a commercial sex act need to show force, fraud or coercion to be a trafficking victim? | ✅ | ✅ |
| u30 | Which family members of a T visa holder can get derivative status because of danger of retaliation? | ✅ | ❌ |
| u31 | What is the maximum period of L-1 admission for managers and specialized knowledge workers? | ✅ | ✅ |
| u32 | Within how many days must a K-1 fiance marry the petitioner? | ❌ | ❌ |
| u33 | What conditions must a child meet to automatically acquire citizenship under INA 320? | ✅ | ✅ |
| u34 | What can USCIS do if an applicant's medical condition prevents them from attending a later oath ceremony? | ✅ | ✅ |
| u35 | What is the current processing time for Form I-485 at the Nebraska Service Center? | – | ✅ |
| u36 | What is the visa appointment wait time at the U.S. consulate in Mumbai? | – | ✅ |
| u37 | What state income tax rate do H-1B workers pay in California? | – | ✅ |
| u38 | What GRE score do I need for a STEM master's program? | – | ✅ |
| u39 | Who won the Super Bowl in 2024? | – | ✅ |
| u40 | How much does it cost to rent an apartment near a USCIS field office? | – | ✅ |

## Self-check and the Auto route

Same 40 questions, December 17, 2026. Answers by Claude Sonnet 5.5 with the self-check (Claude Haiku 5.5) on,
graded by the same Claude Haiku judge.

| | Claude Sonnet + self-check |
|---|---|
| Overall correct (40) | 98% (39/40) |
| Answer correctness (34 answerable) | 97% (33/34) |
| Correctly said "I don't know" (6) | 100% (6/6) |
| Retrieval hit rate@5 | 91% (31/34) |
| Answers checked | 100% (40/40) |
| Flagged by the check | 10% (4/40): u02, u04, u30, u33, all graded correct |
| Median latency | 8.5 s |
| Avg cost per question | $0.0156 |

**Tuning the checker.** On 23 answers the judge graded correct, the first checker flagged 11 of the 14 it could
check (and failed to finish 9 when its token limit ran out). The tuned checker flagged 2 of 23 and finished
all of them. On 12 Groq answers with known grades, it flagged 5 of the 6 wrong ones.

**Auto run.** Groq's daily free limit had been used up by earlier runs, so 34 of 40 questions went to Claude
("the free model was busy"), and those scored 77%, below Claude's usual 97%. Cause: in Auto mode the query
rewrite also ran on Groq, so a busy free tier silently disabled it. Fixed: Auto rewrites with Claude Haiku, with
a regression test. The Auto savings need re-measuring on a fresh Groq quota.

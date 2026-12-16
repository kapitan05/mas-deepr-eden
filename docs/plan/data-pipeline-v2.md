# Data pipeline v2: decisions and to-dos (before full regeneration)

Decided 2026-12-07. Status per item: `[ ]` todo, `[x]` done. Evidence goes to
`docs/thesis/ledger.md`.

## Principles
- Train and test on the **same system**: same tools, memory (`folding`), tool
  budget, final-turn behaviour, answer contract, no `run_python`.
- Questions must be **answerable with our tools**: Wikipedia, papers
  (S2 -> OpenAlex), PubMed, `fetch_page` (reads a URL, cannot find pages).
  No open-web search (SearXNG gets blocked; Tavily/Serper need credits).
- Data comes from **running our multi-agent system** with a strong
  self-hosted teacher. No rewriting of DR-Tulu traces (`mode: pipeline` only).

## Stage 1: SFT prompt pool (`data/prompt_pool.py`)
- [ ] Keep DR-Tulu sources `openscholar` (long) and `popqa_tydiqa_en` (short)
      only. Drop `webwalkerqa-silver`, `taskcraft`, `browsecomp_gpt5`,
      `browsecomp_32b`, `searcharena` (about 1,810 of 5,000 now; open web).
- [ ] Drop non-English prompts (729 now, mostly WebWalker).
- [ ] DR-Tulu long questions are already GPT-5-selected ("needs multi-step
      search and synthesis", top ~20% of OpenScholar). Use them as is; take
      more of the 5,704 available. Their selection assumed full-text
      snippets + Google, so measure our yield (gen-proof / small run).
- [ ] Add questions our tools can answer, with human answers:
      3-4 hop MuSiQue, 2WikiMultiHopQA (Wikipedia, closer to FRAMES),
      BioASQ factoid/list (PubMed).
- [ ] Balance ~50% long (papers) / ~50% short (Wikipedia + PubMed).
- [ ] Sources without GPT-5 selection: rely on stage 3 filter (no extra
      prompt scoring unless yield is poor).
- [ ] Re-run decontamination (13-gram vs all test sets) after the change.

## Stage 2: teacher generation (`sft/generate.py`, `generate.yaml`)
- [x] `memory: folding` (keep; Browsers run sequentially within a question,
      questions run in parallel: `concurrency`).
- [x] `supports_code_exec=False` (no sandbox on Eden; DR-Tulu has no code
      tool either).
- [x] Teacher keeps default final turn (tools removed); assembly folds the
      nudge into the last tool result (= student's runtime shape).
- [ ] Teacher A/B on ~50 questions: gpt-oss-120b vs a self-hosted
      Hermes-native teacher (Qwen3-235B class). Compare invalid-call rate,
      final-turn leaks, filter yield, answer quality. Pick before full run.
- [ ] Tool-result cache kept per run (replay for tests).

## Stage 3: filter (`sft/filter.py`)
- [ ] **Short answers = DR-Tulu rule:** keep if exact match (normalized,
      aliases) **or** token-F1 > 0.9 **or** LLM judge says "semantically
      identical" to the reference. Remove the F1 >= 0.6 rule
      (it keeps wrong dates/people, e.g. 25 vs 26 March = 0.67).
- [ ] **Long answers:** must-have criteria: "answers the question" AND
      "cites sources" (judge verdicts), then keep the better of the 2
      samples (pairwise judge). The generic weighted score >= 0.5 goes
      (it passes answers with no citations, or citations with no answer).
- [ ] Judge != teacher where possible (self-grading bias); fallback:
      teacher, documented.
- [ ] Optional, cheap: grounding check (cited URLs must appear in that
      run's tool results).
- [ ] Caps per source and per tool in balancing.

## Stage 4: SFT training
- [ ] Hold out ~5% of questions as SFT validation (eval loss).
- [ ] Quick in-domain check set: ~100 MuSiQue val + ~100 held-out
      OpenScholar.

## Stage 5: GRPO
- [ ] Short part: MuSiQue / 2Wiki / HotpotQA **train** questions not in the
      SFT pool. Reward: exact match, else judge equivalence (binary).
- [ ] Long part: DR-Tulu RL ScholarQA + OpenScholar (1,944), rubric-judge
      reward (weighted rubric compliance).
- [ ] Mix both (matches FRAMES + ResearchQA).
- [ ] No difficulty pre-filter: TRL 1.18.2 already drops groups whose
      rewards are all equal (`compute_advantages`, `frac_zero_std_groups`).
      Monitor `frac_zero_std_groups` and `reward_zero_std_groups`;
      pre-filter only if > ~50% dropped or questions reused over epochs.
- [ ] Small reachability check (~100 DR-Tulu RL questions, SFT model):
      share of rubric items our tools can satisfy (abstracts only).
- [x] Student spec: `final_turn_keeps_tools=True`, `supports_code_exec=False`.
- [ ] Monitor guard `final_turn_leaks`; if > ~5% of final turns, add
      DR-Tulu-style step: return "exceeded allowed tool calls" as a tool
      result once (prefix kept), then fall back to no-tools retry.
- [ ] Judge model for reward: decide (policy itself / gpt-oss-20b W&B /
      Gemini when credits).

## Stage 6: testing
- [ ] Headline: FRAMES (exact match + judge check on mismatches) and
      ResearchQA (rubrics). HealthBench subset as secondary. ResearchRubrics
      and BrowseComp: out of scope with our tools (report or drop).
- [ ] Student eval spec = training spec: `final_turn_keeps_tools=True`,
      `supports_code_exec=False`, `folding`, same tools and budget.
- [ ] Baselines (base Qwen3-4B, teacher), cached tools, 3 seeds.

## Tools
- [x] S2 -> OpenAlex fallback (mas-deepr PR #44).
- [ ] S2 key: email S2 with numbers (wrong key -> 403, ours 200 but 429 at
      0.25-0.33 req/s vs advertised 1 req/s; worked 2026-12-02).
- [ ] Option: local Wikipedia index (free, unlimited, repeatable; GRPO and
      FRAMES).
- [ ] Option: Serper with credits (open web back; est. $150-500 for SFT
      generation + one GRPO run). Only with matching open-web questions.

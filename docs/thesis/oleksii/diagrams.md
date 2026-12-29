# Diagrams


## 1. The three agents (Chapter 4)

```mermaid
flowchart LR
    Q([Question]) --> M[Manager]
    M -->|1-4 sub-questions| B[Browser<br/>one sub-question at a time]
    B <-->|tool calls| T[(Tools)]
    B -->|finding + links| B
    B -->|all findings| S[Synthesizer]
    S --> A([Answer with links])
    T --- T1[Wikipedia]
    T --- T2[Semantic Scholar<br/>or OpenAlex]
    T --- T3[PubMed]
    T --- T4[Open a web page]
```

- All three agents are the same model with different prompts.
- The arrow from Browser to Browser: the next sub-question sees the earlier findings.

## 2. The full pipeline (Chapter 5)

```mermaid
flowchart TB
    D[Questions from public datasets] --> G[Teacher Qwen3-235B<br/>runs our three agents]
    G --> F[Filter<br/>rules + judge gpt-oss-120b]
    F --> SFT[SFT<br/>5 epochs]
    B0[Qwen3-8B] --> SFT
    SFT --> G1[GRPO stage 1<br/>short questions, no judge]
    G1 --> G2[GRPO stage 2<br/>short + long questions, rubrics]
    B0 -.-> E
    SFT -.-> E
    G2 -.-> E[5 benchmarks<br/>judge gpt-oss-120b]
    P[DR-Tulu-8B<br/>published answers] -.-> E
```

- Solid arrows: training. Dotted arrows: evaluation.

## 3. GRPO on two nodes (Chapter 5)

```mermaid
flowchart LR
    subgraph N1[Node 1: writes the text]
        V[vLLM<br/>current 8B model<br/>2 GPUs]
    end
    subgraph N2[Node 2: trains]
        direction TB
        R[Agents + tools<br/>CPU] --> W[Reward]
        W --> L[Trainer<br/>full fine-tuning<br/>2 GPUs]
    end
    R -->|prompts| V
    V -->|generated text| R
    L -->|new weights| V
    W <--> J[Judge Gemini<br/>stage 2 only]
```

- The weights are sent after every training step.
- Library: TRL.
- Both nodes work at the same time. Node 1 doesn't wait for the trainer.

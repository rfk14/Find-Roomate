## Roommate Finder: Compatibility-Based Roommate Recommendation

### 1. Problem Statement

Students who share a room are often paired by chance or by first-come, first-served housing rules. Mismatched lifestyles, such as different sleep schedules, cleanliness standards, noise levels or smoking, are a common source of conflict, poor sleep and stress. Housing offices rarely have the time to compare lifestyle details by hand.

**Roommate Finder** is an intelligent agent that takes a student's lifestyle questionnaire and recommends the most compatible roommates from a pool of candidates. It applies the student's deal-breakers first (for example, the same work shift), then ranks the remaining candidates by a compatibility score and explains each recommendation in plain language.

**Scope:** an individual course prototype built on small datasets: 750 synthetic sample profiles, 75 real classmates' survey answers stored as codes, and 1,333 rated pairs from another dataset for testing (see the Data Card and `METHODS.md`). It is not a deployed housing system and must not be used for real housing decisions.

**Target user:** students looking for a roommate.
**Input:** the survey questions (gender, work or study shift, sleep schedule, cleanliness, noise level, smoking, pets), plus the student's deal-breakers and how much each habit matters.
**Output:** the top 5 matches with a score, the reasons (same, close or different on each habit) and the points behind each percent.

---

### 2. PEAS Specification

| Element | Specification |
|---|---|
| **P**erformance measure | See 2.1 |
| **E**nvironment | See 2.2 |
| **A**ctuators | See 2.3 |
| **S**ensors | See 2.4 |

#### 2.1 Performance Measures

| Measure | Target | Result |
|---|---|---|
| Precision@5 on 267 held-out rated pairs (`evaluate.py`) | Better than random order | 0.80 (weighted), 0.82 (cosine), random 0.35 |
| NDCG@5 on the same pairs | Better than random order | 0.96 (weighted), 0.96 (cosine), random 0.77 |
| Deal-breaker violations in any output | 0 | 0 (it is a filter, checked by the tests) |
| Response time for one query (825 profiles) | Under 1 second | About 0.01 s (weighted), 0.03 s (cosine) |
| Every recommendation includes reasons | 100% | 100% (every card shows Same / Close / Different and "Why X%?") |
| Fairness | No sensitive attributes (religion, ethnicity, nationality) used | None are collected. Gender is used only if the student picks it as a deal-breaker; it is never scored. |

#### 2.2 Environment

The task environment is the pool of student profiles plus the questionnaire answers the agent receives.

| Property | Classification | Justification |
|---|---|---|
| Observable | **Partially observable** | The agent only sees self-reported answers. It cannot observe real habits, personality changes or how two people would actually get along. |
| Deterministic | **Stochastic** | The real outcome of living together is uncertain, and answers are noisy. (The software computation itself is deterministic: the same input gives the same ranking.) |
| Episodic / sequential | **Episodic** | Each query is independent. A recommendation does not change how the next one is made. (Star ratings are stored, and the student can choose to adopt the weights they suggest, but nothing changes automatically.) |
| Static / dynamic | **Static** | The candidate pool does not change while one recommendation is computed. (It is semi-dynamic between queries, because students can save their answers and join the pool.) |
| Discrete / continuous | **Discrete** | Finite set of candidates, multiple-choice answers, and a discrete action: choose a ranked list. |
| Agents | **Single-agent** | One recommender agent serves one query at a time. If the system later paired everyone at once, other students' choices would make it multi-agent. |
| Known / unknown | **Known** | The rules and scoring are defined by the designer. |

#### 2.3 Actuators

The agent has no physical actuators. It acts through the app's screen:

- The top 5 matches as cards, each with a percent score
- Reasons for each match (which habits are the same, close or different) and the points each habit earned ("Why 82%?")
- Hiding every candidate who breaks a deal-breaker, with a message when nobody is left
- A ranked table of everyone who passed
- Download buttons for the collected ratings and saved answers (CSV)

#### 2.4 Sensors

The agent perceives its environment through software inputs:

- Questionnaire answers entered in the left panel (the same questions as the class survey)
- User settings: deal-breakers, how much each habit counts (sliders) and the matching method
- Candidate profiles: `profiles1.csv` (750 samples) and `real_students.csv` (real students, as codes)
- 1 to 5 star ratings of shown matches ("Would you live with them?")

---

### 3. System Architecture

```mermaid
flowchart LR
    subgraph S["Sensors (inputs)"]
        A["Questionnaire (left panel)"]
        B["Profiles: samples + real students (CSV)"]
        C["Settings: deal-breakers, weights, method"]
    end

    subgraph CORE["Core AI processing"]
        D["Ordinal encoding (answers to 0-1)"]
        E["Deal-breaker filter"]
        F["Method A: weighted habit score"]
        G["Method B: cosine similarity (k-NN)"]
        H["Ranking and explanation"]
    end

    subgraph ACT["Actuators (outputs)"]
        I["Top 5 matches"]
        J["Reasons and points per habit"]
        K["Ratings and CSV downloads"]
    end

    A --> D
    B --> D
    C --> E
    D --> E
    E --> F
    E --> G
    F --> H
    G --> H
    H --> I
    H --> J
    I --> K

    T["267 held-out rated pairs"] -.-> M["Offline evaluation: Precision@5 and NDCG@5 vs random"]
    F -.-> M
    G -.-> M
```

**How the flow works**

1. **Sensors** collect the student's answers, their settings and the candidate profiles.
2. **Ordinal encoding** turns each answer into a number from 0 to 1 that keeps its order (smoking: No = 1, Occasionally = 0.5, Yes = 0).
3. The **deal-breaker filter** removes any candidate with a different answer on a deal-breaker, so no score can override it.
4. **Scoring** compares the student with each remaining candidate using the chosen method: the weighted habit score (1 minus the distance per habit) or cosine similarity of the answer vectors. A habit either person left blank is left out, not guessed.
5. **Ranking and explanation** sorts the candidates and shows the points each habit earned.
6. **Actuators** show the top 5 with reasons, collect star ratings, and offer the data as CSV downloads.
7. **Offline evaluation** (dashed) measures both methods on held-out rated pairs and compares them with random order (`evaluate.py`, the app's Evaluation tab, `METHODS.md`).

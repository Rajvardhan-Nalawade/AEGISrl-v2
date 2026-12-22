# AegisRL v2: Session-Based Deep RL Access Control for Hospital EHR Records

AegisRL is a reinforcement learning access-control agent for electronic health record (EHR) systems. It replaces static role-based access control (RBAC) with a learned policy that looks at the whole session (who is asking, what they are asking for, how fast, and from where) and chooses one of four actions for each request.

The project is built from scratch: a custom Gymnasium environment, tabular Q-learning, DQN and PPO agents written in PyTorch, an explainability module, and a FastAPI service.

---

## Problem

Clinicians need fast access to patient records, especially in emergencies. Attackers include stolen credentials, malicious insiders, scrapers and adaptive attackers who copy normal behaviour. A static RBAC rule either blocks legitimate care or lets attackers through. AegisRL asks a different question: given everything observed in this session so far, what is the least harmful action right now?

## Actions

| Action | Meaning |
|---|---|
| `ALLOW` (0) | Grant the request |
| `DENY` (1) | Block the request |
| `CHALLENGE` (2) | Require step-up MFA before continuing |
| `RESTRICT` (3) | Serve a masked view with sensitive fields removed |

## Design

**Observation.** The agent sees 25 features per request, including role, care-team membership, record sensitivity, off-hours flag, location, request rate, time since last request, MFA results, and an emergency flag. Ground-truth attacker labels are never observed. They are used only by the simulator to compute rewards.

**Environment.** `HospitalSessionEnv` is a multi-step Gymnasium environment. Each episode is one user session, and earlier actions change later observations. Attackers escalate, retreat or switch tactics. Actor types are:

- `LegitClinician` and `EmergencyClinician`
- `StolenCredential`
- `Insider`, who may fake emergencies
- `Scraper`
- `AdaptiveAttacker`, who uses legitimate behaviour as cover

**Reward.** Blocking an attacker earns nothing by itself. Each step an attacker stays active costs a small penalty, and a leak costs more, weighted by record sensitivity. Legitimate requests earn +1 for ALLOW. Denying an emergency clinician costs much more than denying a routine request, so the policy cannot succeed by simply denying everything.

**Agents.**

- Baselines: `RBACPolicy` and `RiskRulesPolicy` (hand-written rules)
- Tabular Q-learning over a discretised 1,152-state space
- DQN with dueling architecture, Double DQN target, replay buffer, soft target updates and Huber loss
- PPO actor-critic with GAE, clipped objective, entropy bonus and bootstrapping of truncated episodes

**Explainability.** Integrated gradients (32 steps) attribute each decision to features. The baseline is a typical mid-session clinician request under the agent's own policy. The completeness check holds to three decimal places.

## Results

Five seeds per learned agent, reported as mean ± std, evaluated on held-out seeds starting at 1,000,000.

| Metric | Tabular Q | DQN | PPO |
|---|---|---|---|
| Overall return | 2.675 ± 0.266 | 3.633 ± 0.032 | 3.644 ± 0.014 |
| Attacks fully stopped | 78.1% | 87.5% | 88.0% |
| Leak per attack (sensitivity-weighted) | 0.313 | 0.175 | 0.141 |
| Legitimate requests challenged | 45% | 15.4% | 23.3% |

**Interpretation.** DQN and PPO are statistically tied on return. PPO leaks less, and DQN challenges legitimate users less often.

**Robustness** (3 seeds per scenario): PPO and DQN were tested under standard traffic, noisy signals, a 95%-legitimate mix, and an adaptive attacker wave. In the realistic mix, DQN scored higher than PPO (7.246 vs 7.123). In the adaptive wave, PPO scored higher (2.635 vs 2.235).

**Spoofed-emergency tests** (some tactics held out from training):

| Scenario | PPO granted | DQN granted |
|---|---|---|
| Real emergencies | 99.9% | 100% |
| Outsider claims emergency | 16.7% | 1.8% |
| Insider claims emergency | 13.2% | 7.5% |
| Disguised attacker (held out) | 75.8% | 62.8% |
| Insider in ED patient (held out) | 61.1% | 33.2% |

## Known Limitations

- A disguised attacker who behaves like a legitimate user during warm-up cannot be detected from the request stream alone.
- An insider who fakes an emergency for a patient who is really in the ED is very hard to separate without break-glass auditing.
- Results come from a simulator. Real hospital traffic will differ.

## Project Structure

```
aegisrl/
  environment/   features.py, actors.py, env.py, vector.py
  agents/        base.py, rules.py, discretize.py, tabular.py, dqn.py, ppo.py
  evaluation/    evaluate.py
  explain.py
api/             schemas.py, store.py, main.py
scripts/         train_*.py, benchmark_seeds.py, robust_check.py, spoof_test.py, charts.py
tests/           test_env.py, test_features.py, test_api.py
models/          saved weights (seeds/ is git-ignored)
reports/         seed_results.json, robustness.json, figures/
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate` instead.

For PyTorch with CUDA, install the wheel from pytorch.org. On this project the CPU was faster than the GPU for the small DQN and PPO networks, so use `--device cpu` when training.

## Usage

Run all commands from the project root, using `python -m`:

```bash
pytest
python -m scripts.train_ppo --device cpu
python -m scripts.benchmark_seeds
python -m scripts.robust_check
python -m scripts.spoof_test
python -m scripts.charts
```

## Running the API

```bash
uvicorn api.main:app --reload
```

The app loads `models/ppo.pt` (override with the `AEGIS_MODEL` environment variable) and writes decisions to the SQLite audit log at `data/audit.db` (override with `AEGIS_DB`).

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Liveness check |
| POST | `/decide` | Get a decision for an access request |
| POST | `/decisions/{id}/challenge-result` | Report the outcome of a CHALLENGE |
| GET | `/decisions` | List recent decisions from the audit log |
| GET | `/simulate` | Run a simulated session |
| GET | `/metrics` | Aggregate session metrics |

Requests are validated with Pydantic v2, which rejects unknown fields and non-finite numbers. Validation errors do not echo the submitted values.

## Reproducibility

- Seeds are fixed. Each training seed uses `seed × 10,000,000` as its offset.
- Evaluation uses held-out seeds starting at 1,000,000, separate from training.
- After any environment change, delete or rename `models/seeds/` before re-running the benchmark, so stale models are not reused.

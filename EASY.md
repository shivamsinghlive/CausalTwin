# CausalTwin, explained simply

*A plain-English guide. No math, no code background needed.*

---

## The one-sentence version

**CausalTwin builds a "digital copy" of a patient so doctors and researchers can
explore "what does the data suggest *might* happen if we tried this treatment?" —
without experimenting on the real person.**

---

## ⚠️ Important: this tool does NOT give medical advice

Read this first, because it shapes everything below.

CausalTwin **does not tell anyone what to do.** It never says *"give this pill"* or
*"don't give this pill."* It is **not** a doctor and does not replace one.

All it does is **summarize patterns in data**:

> *"Based on the records of similar past patients, the estimated effect of this
> treatment is roughly X — with this much uncertainty."*

That's a **statistical estimate**, not a recommendation, a diagnosis, or a
prescription. The decision always belongs to a **qualified human clinician**, who
weighs this information alongside their judgment, the patient, and many things the
data never captures.

Think of it like a **calculator or a weather forecast**, not an oracle:
- A calculator shows you a number; *you* decide what to do with it.
- A forecast says "70% chance of rain"; *you* decide whether to bring an umbrella.

CausalTwin is decision-**support**, never decision-**making**.

---

## The problem it solves

Imagine you're a doctor with a patient, Maria. You're deciding whether to give her
a new blood-pressure drug. The honest question is:

> *"If I give Maria this drug, will she actually be better off in 6 months than if
> I don't?"*

You can only ever do **one** of those things in real life. You give the drug, or you
don't. You never get to see both versions of Maria and compare. That missing
"other version" is the whole difficulty.

CausalTwin creates that **other version** — a simulated twin — so you can compare.

---

## Why this is harder than it sounds (the sneaky trap)

Here's the trap that fools simpler tools.

Look at hospital records and you'll often notice: *"patients who got this drug did
worse."* A naive program concludes **"the drug is bad."**

But wait — **who gets the drug in the first place?** Usually the *sicker* patients.
So of course they look worse afterward. It wasn't the drug; it was that they were
sicker to begin with. The sickness is a **hidden cause** that affects both
*who gets treated* and *how they end up*.

> 🍦 **Classic example:** Ice-cream sales and drowning deaths rise together. Does
> ice cream cause drowning? No — **hot weather** causes both. Mistaking "happens
> together" for "causes" is the #1 mistake, and medicine is full of these traps.

CausalTwin is specifically built to **not** fall for this. It tries to separate
*"the drug actually helped"* from *"healthier people were the ones who took it."*

---

## How it works, in everyday terms

Think of it as four steps:

| Step | Plain English | Everyday analogy |
|---|---|---|
| **1. Find what affects what** | Learn the web of cause-and-effect: which things influence which other things over time. | Drawing a map of dominoes — which domino knocks over which. |
| **2. Account for hidden factors** | Notice the invisible influences (like "how sick someone really is") that bias the picture. | Realizing the *weather* is behind both ice cream and drowning. |
| **3. Learn the rules of the body** | Build a little simulator of how a patient changes month to month. | Like a weather model, but for one patient's health. |
| **4. Press the "what if" button** | Re-run that patient under a *different* treatment choice and watch what happens. | A video-game save point: reload and try the other choice. |

The magic is step 4. Because we built a proper cause-and-effect simulator, we can
**force** a treatment ("give the drug") and honestly watch the ripple effects —
instead of just guessing from people who happened to take it.

---

## What you get out of it

For any patient, CausalTwin can tell you:

- 📈 **A predicted future** under "give the treatment" vs "don't" — month by month.
- 🎯 **The treatment effect**: how much better (or worse) the treatment makes *this
  specific patient*, not just the average person.
- 🤔 **An honesty meter (uncertainty):** it says *"I'm fairly sure"* vs *"this is a
  guess"* instead of pretending to be certain.

---

## A worked example (no code)

**Patient:** Maria, high blood pressure, 6-month horizon.
**Question:** new drug, yes or no?

CausalTwin makes two twins of Maria:

```
                Month →   0     1     2     3     4     5     6
  Twin A: takes the drug  150   146   142   138   135   133   131   ← blood pressure
  Twin B: no drug         150   151   150   152   149   151   150
```

**What the data suggests** (not a recommendation):
- In the records, patients like Maria who took the drug trended **down to ~131**.
- Patients like her who didn't **stayed around ~150**.
- So the **estimated** difference for someone like Maria is about **19 points lower**.
- Honesty meter: *"fairly confident — give or take a few points."*

Notice the wording: *"the data suggests,"* *"estimated,"* *"patients like Maria."*
CausalTwin does **not** conclude *"give Maria the drug."* It hands this estimate to
Maria's doctor, who decides — knowing things the data doesn't, like Maria's other
conditions, preferences, and how she's actually doing today.

That comparison — same person, two possible futures — is the thing you can **never**
get from real life, and the thing CausalTwin is built to *estimate*.

---

## See it run yourself (a 6-line demo)

You don't need to understand the code — just notice that the **answer it computes
matches the truth we secretly built in.** We create a pretend world where we *know*
the real treatment effect, then check whether CausalTwin can recover it.

```python
from causaltwin import CausalTwin
from causaltwin.benchmarks import make_synthetic

data = make_synthetic(n_samples=600, n_timesteps=12)   # a pretend patient population
model = CausalTwin({"epochs": 100}).fit(data["data"], schema=data["schema"])

print("CausalTwin's estimate:", round(model.estimate_ate(data["data"]), 2))
print("The real answer:       ", round(data["true_ate"], 2))
```

**Typical output:**
```
CausalTwin's estimate: -0.44
The real answer:        -0.44
```

It hit the real answer. (Negative just means the treatment **lowers** the bad
outcome — a good thing here.) 🎉

---

## The honest fine print (this matters)

CausalTwin is powerful **but not magic.** Its answers are trustworthy only when the
records contain *enough* of the things that influenced treatment decisions.

If there's a **truly hidden** reason patients got treated that's nowhere in the data,
the tool can be **confidently wrong**. We don't hide this — we built a test for it:

- When the important factors **are** recorded → CausalTwin nails the answer. ✅
- When a crucial factor is **completely hidden** → it can be way off. ❌ (And it has
  an extra mode to help in that case, plus a way to flag *"results may be unreliable
  here."*)

This honesty is on purpose. A medical tool that *knows when it doesn't know* is
safer than one that always sounds confident.

---

## Who would use this, and why it's exciting

- 🏥 **Doctors** — as *one input* when weighing options for an individual, not just
  "the average patient." The doctor still makes the call.
- 💊 **Drug researchers** — pre-explore "what if" scenarios before expensive, slow trials.
- 🔒 **Hospitals & privacy** — generate *fake-but-realistic* patient data to study,
  without exposing anyone's real records.

**The big idea:** move from *"here's what usually happens"* to
*"here's what the data suggests **might** happen if we did **this** — for **this**
person."* That's the leap from describing the past to **safely rehearsing
possibilities** — leaving the actual decision to the people qualified to make it.

---

> **Disclaimer.** CausalTwin is a research and decision-support tool. It does not
> provide medical advice, diagnosis, or treatment recommendations, and its outputs
> are statistical estimates that can be wrong. It is not a substitute for a qualified
> healthcare professional. Any clinical decision must be made by a licensed clinician.

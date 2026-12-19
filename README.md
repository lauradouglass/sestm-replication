# Financial news sentiment and the stability of return rankings

An NYU Courant Machine Learning and Computational Statistics project by Laura Douglas. I adapted Ke, Kelly, and Xiu's [SESTM procedure](https://ssrn.com/abstract=3389884) to public financial news, then tested whether the model's held-out return ranking stayed useful after 2019. This is an exploratory reproduction of the modeling steps, not of the original proprietary sample or its returns.

## Data: what we tried and why the final design changed

The reference study uses timestamped Dow Jones Newswires and CRSP. The public FNSPID-derived data I could work with had **75,417 article–ticker rows**, **70,755 distinct URLs**, and **75 tickers** from 2013 through 2023. Approximately **99.94%** of recorded timestamps were midnight UTC: a date proxy, not evidence the news was tradable at that time. A ticker tag can also reflect a secondary mention rather than the article's main company.

| Path explored | Why it mattered | Decision |
| --- | --- | --- |
| Treat recorded dates as precise intraday timestamps | Could assign a return starting before the article actually appeared. | Rejected. The main analysis is explicitly day-level. |
| Wait seven calendar days | Reduces some timestamp risk but can miss the short-lived response the project is trying to measure. | Considered, then used the first observed trading open **strictly after** the recorded calendar date. |
| Recover real publisher timestamps | Manual checks, original Nasdaq pages, Firecrawl checks, and permitted archived HTML exposed discrepancies and tested the alignment. | Kept as a separate audit. Of 220 archived URLs attempted, 45 yielded times; combined work recovered 55 unique source-timed URLs. One differed by 65.33 hours. The verified label set was too small for a second trained model. |
| Check the ticker tags | A firm mentioned in an article is not necessarily its main issuer. | Used a first-mention diagnostic and inspected publisher tags where available; did not replace the entire corpus with an unverified heuristic. |
| Clean return labels rather than force-fit them | Raw opens and known price splices can create artificial jumps. | Approximate adjusted opens with adjusted-close/close and exclude identified 2020 splice crossings for eight tickers. Enter at the next observed open and exit at the following open. |

Of 57 audited article–ticker observations with recovered times, 56 original entry windows could be assessed; none of those 56 was observed to start before publication. That nonrandom audit does **not** certify the rest of the data or make the study free of look-ahead from incorrect nominal dates.

## The replication, in math

The fixed model trains on **2013–2016**, reserves **2017** for validation, and tests on **2018–2019** and **2020–2023**. Vocabulary and topic weights are frozen before held-out scoring.

### 1. Screen words with training returns

Let $z_{ij}$ be 1 when article $i$ contains word $j$, and let $y_i$ be the matched one-session return. Estimate the conditional up-return frequency and compare it with the training base rate.

$$
f_j = \frac{\sum_i z_{ij}\,\mathbf{1}(y_i>0)}{\sum_i z_{ij}},
\qquad
\hat\pi = \frac{1}{n}\sum_i \mathbf{1}(y_i>0).
$$

Keep $j$ when $|f_j-\hat\pi|\ge 0.08$ and $\sum_i z_{ij}\ge 50$. The training base rate was 0.5174 and the screen retained **517 words**. Binary article presence replaces the occurrence weighting of the reference study.

### 2. Estimate positive and negative topics

Let $d_{ij}$ count a retained word. Normalize selected-word counts to obtain $h_{ij} = d_{ij}/\sum_{k\in\hat S}d_{ik}$, and replace each training return by its normalized rank $\widetilde p_i=\operatorname{rank}(y_i)/n$. With training articles as columns of $H$ and a $2\times n$ matrix $W$ whose rows are $\widetilde p$ and $1-\widetilde p$:

$$
\widehat O = H W^\top(WW^\top)^{-1}.
$$

Normalize each topic column to sum to 1 after clipping any negative entries. No clipping was needed in the fitted baseline. The fitted matrix is $517\times 2$.

### 3. Score an unseen article

Choose the mixture weight $p$ of the positive topic using only the article's words and the two fitted topics, not any held-out returns. For $s=\sum_j d_j$, penalty strength $\lambda=10$, and training mean rank $\tau\approx0.5$:

```math
\begin{aligned}
\widehat{p} &= \operatorname*{arg\,max}_{p\in(0,1)} L(p),\\
L(p) &=
\frac{1}{s}\sum_j d_j \log\!\left(p\,\widehat{O}_{j,+}+(1-p)\,\widehat{O}_{j,-}\right)\\
&\quad+2\lambda\left(\tau\log p+(1-\tau)\log(1-p)\right).
\end{aligned}
```

Average scores by ticker and entry day. On eligible days (at least ten stocks and three distinct scores), compare the average next-open return in the top and bottom quintiles:

$$
S_t=\overline R_{t,\,\text{top 20\%}}-\overline R_{t,\,\text{bottom 20\%}}.
$$

For the extension, estimate $S_t=\alpha+\delta\,\mathbf{1}(t\ge 2020)+\varepsilon_t$ with five-lag HAC errors. Testing $\delta=0$ is different from testing whether either period's mean is nonzero. The cutoff was specified before inspecting this comparison.

## What the extension found

- **Fixed-model stability:** +12.88 gross bps per evaluated day before 2020 (335 days) versus −12.12 afterward (934 days). The −25.00 bps difference has HAC $p=0.0184$ and a 95% interval of [−45.79, −4.21] bps. The change in rank correlation was not significant in the baseline.
- **Matched benchmarks:** compared SESTM with unweighted Loughran–McDonald and ProsusAI FinBERT on common stock-days. SESTM's relative decline against the dictionary had $p=0.0439$, versus $p=0.1530$ against FinBERT. FinBERT saw only a short passage; these are retrospective comparators, not like-for-like deployable strategies.
- **Refit and tune:** fixed-parameter annual four-year rolling refits did not significantly improve temporal stability over the fixed model ($p=0.4395$). The six-spec validation grid and post-hoc 100-day filter produced different eligible samples; neither established a significant gain over untuned rolling. Validation coverage is part of the result, not a footnote.

These are gross, conditional spreads, without trading costs, borrow, turnover, or factor adjustments. The result shows temporal instability in this adapted implementation, not a causal break, a verdict on the original paper, or executable alpha.

## Files

- [Final paper](SESTM_Paper_Laura.pdf), [final replication notebook](ke_kelly_xui_laura_final.ipynb), and [slides (PDF)](SESTM_Replication_and_Extension_Slides.pdf)
- [Extra-credit extension notebook](sestm_extra_credit_final.ipynb): post-2019 test, threshold and benchmark checks, and rolling validation comparisons

Run the replication before the extension in the original research environment. The notebooks reference locally prepared news and price tables, source-audit and rolling helpers, separate Loughran–McDonald data, and FinBERT weights or cached inference. The data and full environment are not bundled here, so this repository is not a one-click reproduction package.

# Proof review, in order of dependence

## 1. Which deviations must a contract deter? All results about weights

**Claim.** Honesty is a best reply for every type exactly when $\beta w x\le P(\mathbb E_x f-\mathbb E_0 f)$ for every admissible comparison. A developer can keep the same honest gap $b$ while choosing any allowed $x,v$.

**Why.** The honest score cancels, the forward score is unchanged in expectation and the fine is the only other payoff. The buyer commits first. Verify that free allocation, a fixed type and the tie rule describe the intended game.

**If false.** Costs of retaining memory, changing honest behavior or restrictions on feasible routes change the incentive constraints. Even a correct statistical bound need not be the sharp price.

## 2. Can one observation law play two roles? Theorems 3 and 4

**Claim.** A path of length $R$ can exhaust the honest budget even when $R>M$.

**Why.** Convexity keeps every intermediate point in $B$. Each step is a feasible deviation for a different starting type. A constant observation at its endpoint is also honest for the next type. A common fine must give that identical sample the same payment. Summing and adding the final move of size $M$ gives both ceilings. The scalar proof uses matching endpoint mixtures.

**If false.** Type-specific contracts, constraints linking $b$ and $v$, or extra observables distinguishing the two laws can break the chain. The upper bound may be too low.

## 3. Does one contrast suffice? Theorem 4

**Claim.** Widths of normalized contrasts approach $R$ even if no contrast attains it.

**Why.** For $t>R$, strictly separate $B-B$ and $tV$. The first contains zero, so the separating normal has positive minimum response. Normalization gives width below $t$. Fix that contrast before increasing $n$. A larger projected shift only increases the rounded charge. Let the width approach $R$ last.

**If false.** The path might give only an upper bound. Interchanging the limits could hide an exploding score range $L_q$.

## 4. Is the ramp uniform? Theorems 3 and 4

**Claim.** The construction deters gains that shrink arbitrarily fast with $n$.

**Why.** Differentiate the rounded expectation before taking limits. Its derivative averages adjacent payment slopes. The same tail bound controls the probability that either grid point leaves the ramp at each admissible mean. Integrating gives an error proportional to $x$ before division by $x$.

**If false.** A developer could choose a vanishing gain that defeats each finite audit. Pointwise convergence alone would leave sharpness open.

## 5. Is the count experiment exact? Theorem 2 and Proposition 5

**Claim.** The endpoint laws bound every contract, and independent rounding attains that bound.

**Why.** Conditional order is uniform under every endpoint law. At fixed honest size one upper threshold dominates against all positive shifts by the common likelihood-ratio ordering. Rounding independent observations with fresh coins gives the same binomial law under every allowed distribution with that mean.

**If false.** Dependence across draws can invalidate the construction. Dependence within a vector is allowed. Check which experiment the buyer actually conducts.

## 6. Can interior offsets or doses be worse? Theorem 2 and Proposition 5

**Claim.** The threshold's worst slope is among the stated endpoint comparisons.

**Why.** The power derivative is unimodal. Once below its running average on the declining side, it stays below. The moving integral of fixed length also has no interior trough because its derivative is the difference of the two endpoint heights. Check the one-sided limits at the support boundaries.

**If false.** A feasible threshold might overstate deterrence. The finite upper bound also uses the exact scalar optimum on the admissible line through $b$.

## 7. What can the lab establish? Interpretation of Theorem 4

**Claim.** A positive conditional weight needs assumptions beyond observed recognition.

**Why.** Later cases must bracket honest losses. Within each coverage group every unit of gain must be equally exposed to masking in expectation. Recognition frequencies alone leave the covariance between recognition and gain unrestricted.

**If false.** A developer can concentrate gains on recognized cases. An invisible route in $V$ forces zero robust credit. The mathematical frontier survives.

## 8. Does calibration date the signal? Proposition 1

**Claim.** The same calibrated joint law can conceal different premiums.

**Why.** An advance signal revealing the outcome on a random subset and later recall on that subset generate the same reports. Strict propriety makes the change valuable in the second economy. Check that the example permits endpoint reports and unrestricted advance signals.

**If false.** Timestamped restrictions could distinguish these economies. The contract results still follow from the assumed score-gain model.

# Order-Functional Divergence, Approximant-Chain Obstructions, and Degree-Two PTF Reductions for the Fourier Entropy–Influence Conjecture

Peiwei Wu and Qian Peng, December 11, 2026.

[Read the note](fourier-entropy-influence-ptf-and-order-barriers.pdf) | [LaTeX source](paper/main.tex) | [Verification suite](verification/verify_all.py)

This research note records exact reductions, partial bounds, and method obstructions for the Fourier Entropy–Influence (FEI) and Fourier Min-Entropy–Influence (FMEI) conjectures. The overarching conjectures (general FEI/FMEI, monotone FEI, and full degree-$2$ PTF FEI) remain open.

## Summary of proved results and obstructions

- **Integrated Signed-Pivotal Bound & Global $Z/I$ Divergence:** We prove $H(f) \le (4 + 2\log_2 e)I(f) + 2(\log_2 e)Z(f)$ for every Boolean function and coordinate order (with $\mathbb{E}_A Z \le 16\sqrt{n}$ on the dense Gaussian quadratic ensemble), and refute $Z(F) \le C\,I(F)$ in every coordinate order using balanced, low-influence, regular, bipartite degree-$2$ PTFs $F = \operatorname{sgn}((bm+1)(L-1)R + \sum_{t=1}^b u_t S_t)$ (while proving $H(F) \le 32 I(F)$ by block querying).
- **Cheap-Query Splitting, Min-Entropy, and Rare-Activation Equivalence:** We prove $H(f) - \frac{1}{2}(H(f_+) + H(f_-)) \le I_i(16 + \log_2(\operatorname{Var}(f)/I_i))$ for all nonconstant Boolean $f$, $H_\infty(\widehat{f}^2) = O(\log(1+I(f)))$ for all degree-$2$ PTFs, and show that any uniform $O(I\log(2+I))$ Shannon bound for degree-$2$ PTFs already implies full degree-$2$ PTF FEI.
- **Approximant-Chain and Product-Mixture Obstructions + Monotone FMEI:** We prove exact middle-level spectral-$L_1$ lower bounds refuting polynomial-in-$j$ approximant chains on Majority, complete-graph threshold-$0$ quadratic PTFs, and linear-size monotone DNFs, establish an $\Omega((w - \log_2 M)_+ I(f))$ cost floor for $M$-component level-product mixtures on width-$w$ Tribes, and give a self-contained proof of monotone FMEI $H_\infty(\widehat{f}^2) \le 42 I(f)$.

## Reproduce the verification

```sh
OMP_NUM_THREADS=1 python3 -I -B verification/verify_all.py
OMP_NUM_THREADS=1 python3 -O -I -B verification/verify_all.py
```

## Build the manuscript

```sh
shasum -a 256 -c SHA256SUMS.txt
SOURCE_DATE_EPOCH=1796947200 tectonic paper/main.tex
cmp paper/main.pdf fourier-entropy-influence-ptf-and-order-barriers.pdf
```

## Authors and licenses

- Peiwei Wu. [ORCID](https://orcid.org/0009-0008-3096-1669)
- Qian Peng, corresponding author, qianpeng@student.unimelb.edu.au. [ORCID](https://orcid.org/0009-0009-2486-2485)

The manuscript, LaTeX source, and documentation are licensed under CC BY 4.0. The Python verification scripts are licensed under the MIT license. [License text](LICENSE) | [Citation metadata](CITATION.cff)

# The late fate of the quantum mixmaster universe with a fluid clock depends on the boundary condition at zero volume

**Arhan Canli** (Quantavane). Preprint, version 1.0, 31 December 2026: [`paper/main.pdf`](paper/main.pdf). Not peer reviewed.

## First, what this is and what it is not
- **A model.** The mixmaster universe is the homogeneous universe of Bianchi type IX, a three-sphere whose three radii change independently. We also treat type VIII. The metric is diagonal, matter consists of perfect fluids, one of which is the clock, and there is no scalar field. Nothing here is a statement about our universe.
- **The wall is put in by hand.** The classical universe reaches the volume V = 0 at a finite value of the clock. There the quantum theory needs a boundary condition, a self-adjoint extension of the Hamiltonian. We call it a wall. There are infinitely many, and the equation does not choose one.
- **Which walls are natural is open**, and so is the question to which of the two kinds below they belong.
- **Everything is about the limit of infinite clock time T**, and some statements only about time averages. No finite clock time separates the two kinds of walls.
- **"Dense" and "generic"** refer to strong resolvent convergence, and generic means a dense G-delta set. This says nothing about a given wall. In the norm topology the corresponding statement is false for some operators of the same abstract kind, and it is open for this model.

## The question
With a fluid P = wρ as clock, for example dust (w = 0) or radiation (w = 1/3), the wall sends the universe back each time, and the clock runs on for ever. Does the volume stay bounded for ever, or does it grow beyond every limit?

## The results
1. **Bounded or away** (types VIII and IX, every −1 ≤ w < 1, every wall, any Λ; the constant ν of the ordering has to be below 3(1 − w)/2, which includes the Laplace–Beltrami ordering). The volume stays bounded in probability for all T if and only if the state is a finite or infinite sum of eigenvectors of the Hamiltonian. A state that is orthogonal to all eigenvectors leaves every bounded range of volumes on time average. The reason is a compactness theorem for the maximal operator, which is hyperbolic. The proof gives no numbers.
2. **Where the condition sits** (types VIII and IX with w ≤ 1/3 and Λ ≤ 0, for w ≤ −1/3 with any Λ; type VIII also up to w = 3/7 with Λ = 0; conditions on further fluids are in the paper). Whether a function belongs to the domain of a wall is decided by its behaviour for V → 0 alone. For type IX with w > 1/3 this is open.
3. **Walls with bounded universes** (type IX, −1/3 < w < 1, Λ = 0, no further fluid). For every real number E the walls with the eigenvalue E are dense. Every countable set of real numbers consists of eigenvalues of some wall.
4. **Walls without bounded universes** (as in 1). The walls without any eigenvalue are a dense G-delta set. For such a wall every state leaves every bounded range of volumes on time average.
5. Both 3 and 4 also hold among the walls that respect time reversal, or the permutations of the three radii, or both.
6. **Type VIII, the contrast** (w ≤ 3/7, Λ = 0, positive energy of the fluid, dust and radiation included). The wall does not matter: the volume tends to infinity in probability for T → ±∞, for every wall.

So for type IX with dust or radiation the late fate depends on the wall, and the wall sits at V = 0.

One part is abstract: for every simple symmetric operator with infinite deficiency indices the self-adjoint extensions without eigenvalues are a dense G-delta set for strong resolvent convergence.

## Relation to our earlier preprints
- [The quantum mixmaster universe with two clocks](https://github.com/arhancanli/quantavane-mixmaster-two-clocks) 1.0 collects what does **not** depend on the wall. With the fluid clock: small volumes stay unlikely for all T at once, the essential spectrum is the whole line for w < 1/2, and the volume tends to infinity for type IX with w < −1/3 and type VIII with w ≤ −1/3. It named as open where the volume goes for type IX with dust or radiation, and type VIII with w > −1/3. New here are results 1 to 5 (of result 2 the case w ≤ −1/3, Λ = 0 is mostly there already) and result 6 for w > −1/3. We use three statements of that preprint, and for result 6 one of its sections.
- [Fast and slow clocks](https://github.com/arhancanli/quantavane-two-clocks) 1.0 compares the two clocks for the flat type I, for every wall.

## What was known
- **David Ruelle** (1969), **Werner Amrein** and **Vladimir Georgescu** (1973) and **Volker Enss** (1978): a compactness of this kind implies that bound states stay and the others leave.
- **Barry Simon** (1995): in a complete metric space of self-adjoint operators the operators without eigenvalues are a G-delta set. We add that in our case this set is dense.
- **John von Neumann** founded the theory of self-adjoint extensions. **Mark Krein, Johannes Brasche, Hagen Neidhardt, Joachim Weidmann, Sergio Albeverio** and **Mark Malamud** studied which spectra extensions can have, as far as we can see inside a gap of the symmetric operator. Here there is no gap for w < 1/2. **Brasche** (2002) also approximated the evolution in a gap by eigenvectors of other extensions, locally uniformly in time.
- **Charles Misner** (1969) named the model and started its quantum theory. **Hervé Bergeron, Ewa Czuchry, Jean-Pierre Gazeau** and **Przemysław Małkiewicz** (2017) proved that the shape part of the Hamiltonian has a discrete spectrum at every volume, which we use. **Xue-feng Lin** and **Robert Wald** (1989, 1990) proved that no type IX universe expands for an infinite time if the matter satisfies the dominant energy condition and has a nonnegative average pressure. **Vincent Moncrief** and **Michael Ryan** (1991) used exponentials like those of result 3 for exact solutions.
- **Steffen Gielen** and **Lucía Menéndez-Pidal** (2020, 2022) showed for flat isotropic universes how the avoidance of the singularity depends on the clock.

The search for earlier work was limited, above all in the mathematical literature (mostly titles and abstracts). We make no claim of priority.

## Programs
The proofs are by hand. Two programs test formulas of the proofs and have controls, false versions that they have to reject. The theorems themselves are not tested numerically. Python 3.9 or newer; `checks.py` needs numpy. Together they take less than a minute.

    cd programs
    pip install numpy
    ./run_and_check.sh python3 exact_checks.py
    ./run_and_check.sh python3 checks.py

On the controls: in the first run of `exact_checks.py` the control of part 2 was itself wrong (it asked that the monomial ξ₁ξ₂ is not an eigenvector, but it is one). In the first run of `checks.py` the false versions of parts 5 and 6 were not seen, because the test functions were so wide that the potential hid the missing terms. The test functions were made narrower, and for part 6 smaller volumes were taken after the second run. The thresholds were not changed. The true formulas passed in every run.

## Status
Not peer reviewed, and nobody outside the project has checked it. The proofs have not been formalized in a proof assistant. They use statements of our first preprint above, which is not peer reviewed either. AI tools were used for assistance in all parts of this work: finding and writing the proofs, the programs, the literature search, the internal checks and the text. The author takes responsibility for the content.

## Licence
Copyright (c) 2026 Arhan Canli (Quantavane). Text: CC BY 4.0 (`LICENSE`). Programs: MIT (`LICENSE-CODE`).

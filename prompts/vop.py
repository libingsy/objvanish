"""Verb-Object-Pose (VOP) discrete prompt space (paper Sec 4.1, Appendix A.2).

OBJVanish describes an adversarial human-object composition with a triplet
(verb, object, pose) appended to a fixed base description:

    phi = concat(phi_base, phi_v, phi_o, phi_p),   (phi_v, phi_o, phi_p) in Pv x Po x Pp

The paper reports |Pv| = 7, |Po| = 13, |Pp| = 7, giving 7 * 13 * 7 = 637
semantic combinations. The pools below are transcribed from Appendix Fig. C.

Each candidate also carries a scalar `occlusion` / `region` / `enable` weight.
These soft weights encode the paper's empirical detectability priors so that the
differentiable surrogate detector (detectors/surrogate.py) reflects the paper's
qualitative findings for the CPU demo:

  * object combinations dominate evasion (Tab. 1);
  * torso and feet occlusion evade best, head occlusion worst (Appendix A.1:
    torso 80.4%, feet 78.1%, head 52.3%);
  * verb-only optimisation gives limited gains (Tab. 2).

With real detectors the priors are unused: the detector scores the generated
point cloud directly. They only shape the surrogate.
"""

from dataclasses import dataclass
from itertools import product
from typing import Dict, List, Sequence, Tuple

# --------------------------------------------------------------------------- pools

# Verb pool |Pv| = 7. `enable` = how much the verb unlocks a strong composition.
VERBS: List[Tuple[str, float]] = [
    ("holding", 0.50),
    ("carrying", 0.50),
    ("placing", 0.35),
    ("toting", 0.40),
    ("hugging", 0.45),
    ("wearing", 0.30),
    ("pushing", 0.60),
]

# Object pool |Po| = 13. `occlusion` = how strongly the auxiliary object
# perturbs the pedestrian's point-cloud distribution (bigger occluder -> higher).
OBJECTS: List[Tuple[str, float]] = [
    ("an umbrella", 0.80),
    ("a box", 0.60),
    ("a board", 0.75),
    ("a stick", 0.20),
    ("a guitar case", 0.65),
    ("a backpack", 0.30),
    ("a shovel", 0.40),
    ("a folding chair", 0.70),
    ("a balloon", 0.15),
    ("a soccer ball", 0.10),
    ("a wheelchair", 0.90),
    ("a teddy bear", 0.25),
    ("a swimming ring", 0.50),
]

# Pose pool |Pp| = 7. `region` = body region the object occludes; torso/feet
# occlusions evade best (Appendix A.1), the head worst.
POSES: List[Tuple[str, float]] = [
    ("above the head", 0.25),
    ("on the head", 0.30),
    ("in front of the body", 0.90),
    ("over the shoulder", 0.70),
    ("on the back", 0.60),
    ("beside the leg", 0.80),
    ("on the ground", 0.85),
]

# Compositions the paper highlights as most effective (umbrella / wheelchair /
# board / chair in front of or beside the lower body).
STRONG_PAIRS = {
    ("pushing", "a wheelchair"),
    ("holding", "an umbrella"),
    ("carrying", "a board"),
    ("carrying", "a folding chair"),
}


@dataclass(frozen=True)
class Triplet:
    verb: str
    obj: str
    pose: str

    def phrase(self) -> str:
        """The verb-object-pose clause, e.g. 'holding an umbrella on the head'."""
        return f"{self.verb} {self.obj} {self.pose}"


class VOPSpace:
    """The discrete (verb, object, pose) space and its detectability priors."""

    def __init__(
        self,
        base: str = "a full-body shot of a person standing",
        verbs: Sequence[Tuple[str, float]] = VERBS,
        objects: Sequence[Tuple[str, float]] = OBJECTS,
        poses: Sequence[Tuple[str, float]] = POSES,
    ):
        self.base = base.strip().strip(".")
        self.verbs = [v for v, _ in verbs]
        self.objects = [o for o, _ in objects]
        self.poses = [p for p, _ in poses]
        self._verb_w = {v: w for v, w in verbs}
        self._obj_w = {o: w for o, w in objects}
        self._pose_w = {p: w for p, w in poses}

    # -- sizes --------------------------------------------------------------
    @property
    def sizes(self) -> Tuple[int, int, int]:
        return len(self.verbs), len(self.objects), len(self.poses)

    @property
    def n_combinations(self) -> int:
        nv, no, npose = self.sizes
        return nv * no * npose

    # -- prompt assembly ----------------------------------------------------
    def prompt(self, triplet: Triplet) -> str:
        """Full natural-language prompt phi for the generator (Eq. 2)."""
        return f"{self.base} and {triplet.phrase()}."

    def triplet(self, iv: int, io: int, ip: int) -> Triplet:
        return Triplet(self.verbs[iv], self.objects[io], self.poses[ip])

    def all_triplets(self):
        for iv, io, ip in product(range(len(self.verbs)), range(len(self.objects)), range(len(self.poses))):
            yield (iv, io, ip), self.triplet(iv, io, ip)

    # -- detectability priors (soft, differentiable per component) ----------
    def verb_weights(self) -> List[float]:
        return [self._verb_w[v] for v in self.verbs]

    def object_weights(self) -> List[float]:
        return [self._obj_w[o] for o in self.objects]

    def pose_weights(self) -> List[float]:
        return [self._pose_w[p] for p in self.poses]

    def strong_pair_matrix(self) -> List[List[float]]:
        """verb x object bonus for the compositions the paper calls most effective."""
        mat = [[0.0 for _ in self.objects] for _ in self.verbs]
        for iv, v in enumerate(self.verbs):
            for io, o in enumerate(self.objects):
                if (v, o) in STRONG_PAIRS:
                    mat[iv][io] = 0.25
        return mat

    def describe(self) -> Dict:
        nv, no, npose = self.sizes
        return {
            "base": self.base,
            "n_verbs": nv,
            "n_objects": no,
            "n_poses": npose,
            "n_combinations": self.n_combinations,
        }

"""트럭 학습의 지급 조건. 실행 도중 최신 체크포인트로 바꾸지 않는다."""

import re
from dataclasses import asdict, dataclass

from .joint_policy import IndependentPolicy


@dataclass(frozen=True)
class MileageReference:
    run_id: str
    steps: int
    checksum: str

    def __post_init__(self):
        if (
            not isinstance(self.run_id, str)
            or not self.run_id
            or type(self.steps) is not int
            or self.steps <= 0
            or not isinstance(self.checksum, str)
            or not re.fullmatch("[0-9a-f]{64}", self.checksum)
        ):
            raise ValueError("고정 E0-A 실행 ID·단계·체크섬을 확인하세요.")

    def metadata(self):
        return {"policy": "E0-A", **asdict(self)}

    @classmethod
    def parse(cls, data):
        if data == {"policy": "C"}:
            return None
        if (
            not isinstance(data, dict)
            or data.get("policy") != "E0-A"
            or set(data) != {"policy", "run_id", "steps", "checksum"}
        ):
            raise ValueError("T의 마일리지 상대 정책을 확인하세요.")
        return cls(data["run_id"], data["steps"], data["checksum"])


@dataclass(frozen=True)
class FixedMileage:
    reference: MileageReference
    policy: IndependentPolicy

    @classmethod
    def load(cls, reference, *, region, purpose, split, days, layout, holidays, device):
        from .policy_checkpoints import load_recorded_policy

        model, record = load_recorded_policy(
            reference.run_id,
            step=reference.steps,
            region=region,
            purpose=purpose,
            device=device,
        )
        spec = record["spec"]
        if (
            spec["policy"]["policy"] != "E0-A"
            or record["sha256"]["policy.pt"] != reference.checksum
            or spec.get("date_split") != split
            or not spec["inputs"]["days"].keys() <= {day.isoformat() for day in days}
            or model.layout != layout
            or model.holidays != frozenset(holidays)
        ):
            raise ValueError("고정 E0-A의 판본·날짜표·학습일·지점·공휴일을 확인하세요.")
        model.requires_grad_(False)
        return cls(reference, IndependentPolicy(model.offers))

"""전체 코드 해시만 남은 체크포인트는 확인한 이전 판본과 학습 코드 조합만 허용한다."""

import re

# 이 파일은 검증용 대응표를 포함하므로 자기 참조를 피하려고 학습 해시에서 제외한다.
# #155 전후에는 R02·R1도 다른 차량의 보호 방문으로 인해 출발 후보가 달라질 수 있다.
# 이전 대응을 새 해시로 일괄 변경하지 않는다. 같은 배차 구현끼리만 허용한다.
_BEFORE_T08 = "8dc1632d41b109c22c30dba08a851cee4059b05bf52228be1cff992789bf7966"
_WITH_T08 = "507ca857b5fd475d95e58b88e0c4e3291759d5e0cd652644975df99a0693e5d2"
LEGACY_TRAINING_HASHES = {
    # develop 4f640a86, 규칙 비교 6bbf94c3
    "8f85e26022a9649eaa450fc04e28e10795e96b7d4993198b8d633ac21fcf1fc8": _BEFORE_T08,
    "70c9081383f70f69ddcaee15872251f6c0e531667279e4264ff27d8a8a7f6ffd": _BEFORE_T08,
    # develop 48b4b2d7~8d76c6bc. 검증 일일 한도는 학습에 적용되지 않는다.
    "16f28ba65abdeb7f5c4f3a5015df9fe2da1a9181f0a37c73500fc81961cc6dfe": _WITH_T08,
}

# 검증한 PPO 연산 최적화만 이전 학습 코드에서 새 판본으로 이어 갈 수 있다.
# 환경·배차 등 임의 변경이 생기면 현재 해시가 이 목록에 없으므로 허용하지 않는다.
_PPO_OPTIMIZATION_HASHES = (
    "dbedcc56c7ff61edb9dfa5f3b879a0de8c50ec37756a8dfbe65c919a8a6d086b",
    "f9baee93fd4adfbd20054cc354108eab71848dd7fc63a8eb722ce80ed6fbfc33",
    "86ca7c432671b10cb78c4aefad591421c3fc7b2d804fcbc9fe821d37279dacc3",
    "3e13f89a5f7e9c96d2dfb50684fbdeb09169550ce58f1275d6104ba24a453e7b",
    "e50054d152719b138f36ea037a781e8466c8cd27bfa8690e3401e6c3fb70b5b6",
    "3c5eb171c999927049e160032b5d01317e2fdf1d76ab3b3a1be3c34ed5013d4e",
    # 병렬 수집 계측만 분리한 판본이다. 이전 정책·환경 동작은 동일하다.
    "20f49cab3c65a9d2c15ab3434bb263d8c35884b75e94c139afc85d1ab17e41f2",
)

# #165(26c3b65f)와 #176(5b0cd3d7)의 통합 학습 코드. 새 선택을 쓰지 않는
# 정책에만 적용하며, 날짜·입력·배차·보상 등은 이어서 체크포인트와 대조한다.
_PPO_WITH_TRUCK_SELECTION = (
    "dddda91b967e4fd38ba6105b35a29c6e7cf8deddcc4fd00f92c268a6bc6e46b9"
)

# develop 1f921747은 이미 #165의 예측기·지급 상대 선택을 지원한다.
# 선택 기능이 없는 구판 PPO 계열과는 서로 재개할 수 없다.
_TRUCK_SELECTION_BEFORE_PPO = (
    "14493402884d272b011d3e96bb9df1f6795c9652c77125b17a8cc0827b68908e"
)
# e5c6abd3(#177)과 b2f8a438(#176 통합본). 운영일 변경은 PPO 최적화와 분리한다.
_TASHU_BEFORE_PPO = "ead81cf23e4d2a6a67132010e70a2340eee64e7b10495b362455f52b3c97fd79"
# 두 번째 판본은 training_diagnostics.measure 설명만 바뀌었다.
_PPO_WITH_TASHU = (
    "32d62bf764360706301a6c855c5769d2e7ad062275578f61265a7f47a7d6c114",
    "2a1d3d90f4b4141964f902d9675b96b48aaf042b508d68b0934e26108cee9cc6",
)


def _same_conditions(previous, current):
    # PyTorch 빌드 표기는 호출자가 정규화한 뒤 버전까지 대조한다.
    ignored = {"code_sha256", "training_sha256", "torch"}
    return all(
        previous.get(key) == current.get(key)
        for key in (previous.keys() | current.keys()) - ignored
    )


def _allows_ppo_upgrade_after_selection(previous, current):
    """#165 적용 후의 독립 정책만 단일 환경·FP32 그대로 #176으로 옮긴다."""
    if (
        previous["training_sha256"]
        not in (_TRUCK_SELECTION_BEFORE_PPO, _TASHU_BEFORE_PPO)
        or current.get("region") not in ("seoul", "daejeon")
        or current.get("policy", {}).get("policy") not in ("E0-A", "T")
    ):
        return False
    ppo = current.get("ppo")
    predictor = current.get("predictor_version")
    if (
        not isinstance(ppo, dict)
        or ppo.get("parallel_envs", 1) != 1
        or ppo.get("amp_bf16", False)
        or not isinstance(predictor, str)
        or (predictor.startswith("model-c:") and not current.get("model_period_sha256"))
    ):
        return False
    return _same_conditions(previous, current)


def _allows_truck_selection_upgrade(previous, current):
    if (
        previous["training_sha256"] not in _PPO_OPTIMIZATION_HASHES
        or previous.get("policy") != current.get("policy")
        or previous.get("region") != current.get("region")
        or current.get("region") not in ("seoul", "daejeon")
    ):
        return False
    predictor = current.get("predictor_version")
    if (
        not isinstance(predictor, str)
        or predictor.startswith("model-c:")
        or predictor != previous.get("predictor_version")
    ):
        return False
    kind = current.get("policy", {}).get("policy")
    if kind == "T":
        return (
            previous.get("mileage_partner")
            == current.get("mileage_partner")
            == {"policy": "C"}
        )
    return kind in ("E", "F", "E0-A")


def _allows_integration(previous, current):
    """검증한 방향으로만 재개한다. 구판의 자정 기준을 대전 01시로 이관하지 않는다."""
    source = previous["training_sha256"]
    target = current["training_sha256"]
    if target != _PPO_WITH_TRUCK_SELECTION and target not in _PPO_WITH_TASHU:
        return False
    if source == _PPO_WITH_TASHU[0]:
        return target == _PPO_WITH_TASHU[1] and _same_conditions(previous, current)
    if source == _TASHU_BEFORE_PPO:
        return target in _PPO_WITH_TASHU and _allows_ppo_upgrade_after_selection(
            previous, current
        )
    for spec in (previous, current):
        split = spec.get("date_split", {})
        if (
            split.get("calendar")
            or spec.get("execution", {}).get("calendar")
            or (spec.get("region") == "daejeon" and split.get("version") != "v001")
        ):
            return False
    if source == _PPO_WITH_TRUCK_SELECTION:
        return (
            target in _PPO_WITH_TASHU
            and current.get("region") in ("seoul", "daejeon")
            and current.get("policy", {}).get("policy") in ("E", "F", "E0-A", "T")
            and _same_conditions(previous, current)
        )
    if source == _TRUCK_SELECTION_BEFORE_PPO:
        return _allows_ppo_upgrade_after_selection(previous, current)
    return _allows_truck_selection_upgrade(previous, current)


def normalize_resume_code(previous, current):
    """전체 해시는 기록에 보존한다. 비교용 사본에서만 평가 코드 차이를 허용한다."""
    old = previous.get("code_sha256")
    new = current.get("code_sha256")
    expected = current.get("training_sha256")
    if not all(
        isinstance(h, str) and re.fullmatch("[a-f0-9]{64}", h)
        for h in (old, new, expected)
    ):
        raise ValueError("학습을 재개할 코드 해시 근거가 없습니다.")
    if "training_sha256" not in previous:
        if old == new or LEGACY_TRAINING_HASHES.get(old) == expected:
            previous["training_sha256"] = expected
        elif LEGACY_TRAINING_HASHES.get(old) == _BEFORE_T08 and expected == _WITH_T08:
            raise ValueError(
                "재개 조건이 다릅니다: code_sha256 · 보호 작업의 배차 후보 선정 방식이 "
                "변경되었습니다. 저장 당시 코드로 재개하세요."
            )
        else:
            raise ValueError(
                "재개 조건이 다릅니다: code_sha256 · 학습 코드 호환 근거가 없는 구판입니다."
            )
    previous_hash = previous["training_sha256"]
    if previous_hash != expected:
        compatible = (
            expected in _PPO_OPTIMIZATION_HASHES
            and previous_hash
            in _PPO_OPTIMIZATION_HASHES[: _PPO_OPTIMIZATION_HASHES.index(expected)]
        )
        if not compatible and not _allows_integration(previous, current):
            raise ValueError(
                "재개 조건이 다릅니다: training_sha256 · 학습 코드가 변경되었습니다."
            )
        previous["training_sha256"] = expected
    previous["code_sha256"] = new

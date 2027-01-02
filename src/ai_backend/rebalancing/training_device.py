"""PPO 장치 선택. 화면을 열 때는 선택 의존성인 PyTorch를 불러오지 않는다."""

DEVICES = ("auto", "cpu", "cuda")


def resolve_device(requested: str) -> str:
    """GPU를 명시한 경우에는 CPU로 조용히 전환하지 않는다."""
    if requested not in DEVICES:
        raise ValueError("학습 장치는 auto, cpu, cuda 중 하나여야 합니다.")
    if requested == "cpu":
        return "cpu"

    import torch

    try:
        if torch.cuda.is_available():
            # 드라이버가 장치를 열거해도 현재 빌드가 커널을 실행하지 못할 수 있다.
            torch.ones(1, device="cuda").sum().item()
            return "cuda"
    except (RuntimeError, OSError, AssertionError) as exc:
        if requested == "cuda":
            raise RuntimeError(
                f"CUDA 초기화 실패 · NVIDIA 드라이버와 PyTorch를 확인하세요. {exc}"
            ) from exc
    if requested == "cuda":
        raise RuntimeError(
            "CUDA GPU를 사용할 수 없습니다. NVIDIA 드라이버를 확인하고 "
            "uv run --locked --group rl-cuda python -m ai_backend.ui.dashboard 로 다시 실행하세요."
        )
    return "cpu"


def check_bf16(device: str) -> None:
    if device == "cuda":
        import torch

        if torch.cuda.is_bf16_supported(including_emulation=False):
            return
    raise ValueError(
        "BF16 혼합 정밀도는 하드웨어 BF16 연산을 지원하는 CUDA GPU가 필요합니다."
    )


def device_label(device: str) -> str:
    if device == "cuda":
        import torch

        return f"GPU · {torch.cuda.get_device_name()}"
    return "CPU"

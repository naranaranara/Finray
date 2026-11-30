# Fin Ray 에너지 학습 논문 코드 공개와 재현

이 가이드는 직접 시간 질의형 Fin Ray 모델의 42,000회 A/B 비교를 대상으로 한다. A는 기존 PGR 감독학습을 사용한다. B는 여기에 내부 자유도를 정적 소거한 손가락 탄성·중력 에너지와 예측된 구를 기준으로 한 접촉 벌점을 하나의 준정적 위치에너지로 적용한다. 두 군은 같은 Π 기반 인양 궤적 구조를 쓴다.

공개 저장소에는 소스 코드와 문서를 제공한다. 동결 설정과 실험 자료의 기대 경로는 아래에 정리했다. 논문 표 재현에는 별도로 배포할 최종 체크포인트와 검증용 데이터가 필요하다. 학습 재현에는 원본 초기화·중간 체크포인트, TRAIN 데이터, 동결된 질의 계획이 추가로 필요하다. 아래 경로는 저장소 루트 기준이다.

## 1. 코드 배포 목록

### 학습 및 예측

`train_energy.py` 진입점의 실제 import에서 확인한 프로젝트 Python 파일은 38개다. graphNN에서 TRAIN 한 조건의 CPU 순전파와 두 손실 계산까지 확인했다.

- 실험 진입점과 위치에너지 구현은 `runs/finray_energy_training/{train_energy,energy_fast}.py`다.
- 모델·질의 구성과 보조 함수는 `runs/finray_lift_decomposition/run.py`, `runs/finray_direct_pgr/{query,train,replay}.py`, `runs/finray_direct_pgr_pi_prior/arm.py`, `runs/finray_pgr_relative_motion_pilot/train_ab.py`에 있다. 이 중 `finray_direct_pgr/replay.py`는 공용 `run.py`가 import한다.
- `src/pgr/`의 직접 확인 범위는 아래와 같다. 공개본에는 패키지 디렉터리 구조와 `pyproject.toml`을 함께 보존한다.

  | 경로 | 로드된 Python 파일명 |
  |---|---|
  | `src/pgr/` | `__init__.py`, `inference.py`, `inference_sofa.py` |
  | `src/pgr/data/` | `__init__.py`, `contracts.py`, `grip.py`, `grip_rotation.py`, `sofa.py`, `trajectory.py` |
  | `src/pgr/evaluation/` | `__init__.py`, `grip.py` |
  | `src/pgr/geometry/` | `__init__.py`, `grip.py` |
  | `src/pgr/losses/` | `__init__.py`, `pgr.py` |
  | `src/pgr/models/` | `__init__.py`, `baseline.py`, `factory.py`, `grip.py` |
  | `src/pgr/physics/` | `__init__.py`, `contact_balance.py`, `contact_constraints.py`, `corotated.py`, `inertia.py`, `sofa_free_motion.py` |
  | `src/pgr/training/` | `__init__.py`, `checkpoint.py`, `grip.py`, `pushforward.py`, `sofa.py` |

### 검증 재생 및 채점

- 42,000회 validation 재생은 `runs/finray_energy_training/replay.py`를 사용한다.
- A seed 11의 원본 실행 경로는 `runs/finray_lift_decomposition_long/{long.py,score.py,protocol.json}`이다.
- A/B 채점, 표 비교, 바닥 하한, 그림은 `runs/finray_energy_training/{score,compare,floor_structure,score_floor_check,viz_seed11}.py`를 사용한다.
- 채점 의존성은 `runs/finray_label_curve/score_curve.py`, `runs/finray_direct_pgr/score_direct.py`, `runs/finray_direct_pgr_train_audit/compare.py`, `runs/finray_direct_pgr_pi_prior/compare_arms.py`, `runs/finray_contact_benchmark/{contact,combine}.py`, `runs/finray_surface_cadence/{score,surface_checks}.py`, `src/pgr/evaluation/sofa_quality.py`다.

## 2. 배포할 설정과 실험 자료

| 목적 | 원래 경로에 둘 자료 |
|---|---|
| 동결된 학습 설정 | `runs/finray_energy_training/{protocol.json,lambda_E.json}` |
| 공용 모델 및 질의 설정 | `runs/finray_lift_decomposition/protocol.json`, `runs/finray_direct_pgr/{protocol.json,training_plan.json}`, `runs/finray_direct_pgr_pi_prior/pi_values.json` |
| 채점 기준 | `runs/finray_contact_benchmark/protocol.json` |
| A/B 재학습 | `runs/finray_lift_decomposition/output_s{11,23,47}/`에 B용 `update_000000.pt`, 대응 `.json`, `setup.json`. A seed 23·47의 이어 학습에는 `update_004200.pt`와 대응 `.json` |
| λ 검증과 원본 A seed 11 재현 | `runs/finray_lift_decomposition/output_s11/update_004200.json`. λ를 다시 보정하거나 A seed 11을 이어 학습할 때는 같은 이름의 `.pt`도 필요 |
| 논문 표 재현 | A seed 11은 `runs/finray_lift_decomposition_long/output_s11/`, 나머지 군은 `runs/finray_energy_training/{A,B}_s*/`의 `update_042000.pt`와 대응 `.json`. 예측을 배포할 경우 각 조건의 `positions.npy`, `rotations.npy`, `rollout.json`도 포함 |
| 학습·검증 데이터 | `data/finray_sofa_settled_floor_v2/manifest.json`과 TRAIN 14조건·validation 8조건의 완전한 로컬 디렉터리 |
| 표·그림 출처 | `compare_s<seed>_A_B.json`, 바닥 하한 보조 비교의 `floor_structure_check/compare_s11.json`과 `shifts_A_s11_B_s11.json`, 그림의 `figures/seed11_A_vs_B.png`. 각 군의 원시 `validation/update_042000/summary.json`도 함께 보존 |

학습 시작 시 TRAIN 14조건의 manifest에 봉인된 파일 406개를 확인한다. 입력 배열과 함께 `source_metadata/`를 보존한다. B는 그 안의 `common_config.json`과 `reference.npz`로 강성을 조립하고, 학습 중 TRAIN 판정은 `outcome.json`도 읽는다. 데이터 형식은 [SOFA 데이터 안내](../../docs/FINRAY_SOFA_DATA.md)에 있다.

프로토콜과 Π 표는 파일 바이트 단위로 검증한다. 체크아웃 이후 줄바꿈과 인코딩을 포함해 원본 SHA256이 일치해야 한다. `lambda_E.json`은 TRAIN 보정 체크포인트 봉인 및 첫 100개 질의와 대조한다. 데이터와 체크포인트를 별도 저장소에 제공할 경우 다운로드 위치, SHA256, 압축을 푼 뒤의 상대 경로를 같이 제공한다.

## 3. 실행 순서

Windows에서 확인한 환경이다. 아래 명령은 저장소 루트에서 실행하며 `conda run`의 환경 이름은 설치에 맞춘다.

| 작업 | 확인한 환경 |
|---|---|
| 학습과 재생 | `graphNN`, Python 3.10.20, PyTorch 2.1.0+cu121, PyTorch Geometric 2.2.0, NumPy 1.26.4, SciPy 1.15.3, threadpoolctl 3.6.0 |
| 채점과 그림 | `base`, Python 3.8.8, NumPy 1.19.5, SciPy 1.6.2, Numba 0.53.1. 그림은 Matplotlib 3.3.4, HDF5 원자료 가공은 h5py 3.1.0 |

### 배포 체크포인트로 표 재현

학습·재생 프로세스에는 GPU 하나를 노출한다. `nvidia-smi -L`에서 선택한 GPU UUID로 아래 예시의 값을 바꾼다. B seed 11 예시는 다음과 같다.

```powershell
$env:CUDA_VISIBLE_DEVICES = 'GPU-<uuid>'
conda run -n graphNN python -B runs/finray_energy_training/replay.py --arm B --seed 11
conda run -n base python -B runs/finray_energy_training/score.py B_s11
```

A seed 11의 재생·채점은 원본 경로를 사용한다. 배포된 재생 배열을 사용할 경우 각 군의 재생 명령을 건너뛰고 채점부터 실행할 수 있다. 깨끗한 출력 폴더를 사용하면 기존 재생·채점 파일이 재사용되는 일을 피할 수 있다.

```powershell
conda run -n graphNN python -B runs/finray_lift_decomposition_long/long.py replay --arm output --seed 11
conda run -n base python -B runs/finray_lift_decomposition_long/score.py output_s11
conda run -n base python -B runs/finray_energy_training/compare.py --seed 11
```

seed 23·47의 A/B는 모두 `finray_energy_training/replay.py`와 `score.py`를 사용한다. 각 seed의 두 군을 채점한 뒤 `compare.py --seed 23` 또는 `--seed 47`로 대응 비교를 만든다. 그림 예시는 `conda run -n base python -B runs/finray_energy_training/viz_seed11.py`다.

### 학습 재현

B 세 군은 0회에서 시작한다. A seed 23·47은 원본 Adam 상태와 함께 4,200회에서 이어서 42,000회까지 학습한다. A seed 11을 다시 만들 때는 원본 장기 실행 진입점을 사용한다. 이미 같은 이름의 출력 디렉터리가 있는 경우 재현용 작업 사본을 사용한다.

```powershell
foreach ($seed in 11, 23, 47) {
    conda run -n graphNN python -B runs/finray_energy_training/train_energy.py train --arm B --seed $seed
    if ($LASTEXITCODE -ne 0) { throw "Training failed for B seed $seed" }
}
foreach ($seed in 23, 47) {
    conda run -n graphNN python -B runs/finray_energy_training/train_energy.py train --arm A --seed $seed
    if ($LASTEXITCODE -ne 0) { throw "Training failed for A seed $seed" }
}
conda run -n graphNN python -B runs/finray_lift_decomposition_long/long.py train --arm output --seed 11
```

논문 설정은 배포된 `lambda_E.json`을 사용한다. 독립 재보정은 해당 파일이 없는 별도 작업 사본에서 `conda run -n graphNN python -B runs/finray_energy_training/train_energy.py calibrate`로 실행한다.

### 바닥 하한과 독립 마찰 평가

바닥 하한은 각 시점의 구 중심 높이를 `max(예측 높이, 바닥 높이 + 구 반지름)`으로 제한하는 예측 후 처리다. A와 B에 같은 하한을 적용한다. seed 11 결과를 본 뒤 정한 처리이므로 논문에는 적용 전후를 함께 제시하고, 동결된 관통 30% 기준은 원래 출력에서 판정한다.

```powershell
conda run -n base python -B runs/finray_energy_training/floor_structure.py A_s11 B_s11
conda run -n base python -B runs/finray_energy_training/score_floor_check.py
```

현재 하한·채점 CLI는 seed 11 예측을 대상으로 한다. 독립 마찰 평가에 포함할 자료는 `data/finray_friction_sweep_v1/`의 `mu_test` 6조건과 사전 동결된 \`runs/finray_mu_generalization/pi_predictions.json\`이다. 이 자료는 동결 모델의 1회 평가에만 사용한다. 하한 적용 전후의 결과는 같은 예측에서 계산한다.

## 4. 공개 직전 확인

- 논문에 포함할 표마다 seed, 군, 체크포인트 SHA256, 데이터 분할, 바닥 하한 적용 여부를 연결한다. 전체 seed 또는 μ test 표를 포함한다면 해당 재생·채점 명령과 결과를 동결된 공개본에서 확인한다.
- 데이터와 체크포인트의 배포 권한, 코드 라이선스, 논문 인용 정보를 기록한다. 배포 파일에서 로컬 사용자 경로·NAS 경로 등 내부 정보를 확인한다. 봉인된 메타데이터의 공개판이 필요하면 별도 버전으로 만들어 해시와 로더를 대조한다.
- 깨끗한 체크아웃에서 환경을 복원하고, 배포 자료로 체크포인트 복원 → validation 재생 → 채점 → 표 재생성을 확인한다. 검증 결과와 배포 버전 식별자를 함께 기록한다.

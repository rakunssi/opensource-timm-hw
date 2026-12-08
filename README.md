# 오픈소스 프로젝트 실행 실습 보고서

## 1. 문제 분석

GitHub에 공개된 오픈소스 딥러닝 프로젝트인 `pytorch-image-models(timm)`를 로컬 환경에 구축하고, 사전 학습된 이미지 분류 모델을 활용하여 새로운 이미지를 분류하는 과제를 다룬다. 오픈소스 소프트웨어는 프로젝트마다 요구하는 Python 버전과 외부 패키지 라이브러리의 의존성이 서로 다르기 때문에, 기존 시스템 환경과의 충돌을 방지하려면 독립된 가상환경을 구성한다. 또한 프로젝트 저장소에서 소스코드를 복제(Clone)한 뒤 `requirements.txt`와 실행 스크립트(`inference.py`)가 요구하는 패키지를 정확히 설치하고, ImageNet-1K 데이터셋으로 학습된 `mobilenetv3_large_100` 모델을 CPU 환경에서 구동하여 입력 이미지 5장에 대한 상위 예측 라벨과 확률값을 도출한다.

## 2. 실습 목표

Conda를 활용하여 `tihw`라는 새로운 이름의 독립적인 Python 3.12 실행 환경을 구축하는 것이 첫 번째 목표이다. 두 번째로 GitHub 원격 저장소에서 `pytorch-image-models` 프로젝트를 로컬 환경으로 다시 복제하고, 프로젝트 실행에 필요한 모든 패키지 라이브러리를 설치하여 오류 없이 실행 가능한 상태를 만드는 데 중점을 두었다. 마지막으로 ImageNet 1,000개 클래스 목록에 포함된 새로운 이미지 5장(`lorikeet`, `goose`, `coucal`, `jacamar`, `sea lion`)을 수집하고, `mobilenetv3_large_100` 모델을 사용해 각 이미지의 분류 결과와 예측 확률을 정량적으로 확인·분석하는 것을 최종 목표로 삼았다.

## 3. 실습 내용

먼저 작업 디렉터리(`C:\Users\jiny7\condahw`)로 이동하여 

<img width="569" height="210" alt="image" src="https://github.com/user-attachments/assets/2aff3d4d-5c34-4551-b627-3f8b3e8099b7" />

`git clone https://github.com/huggingface/pytorch-image-models` 명령어를 실행함으로써 오픈소스 저장소의 전체 소스코드와 설정 파일을 로컬 환경에 복제하였다.

<img width="569" height="108" alt="image" src="https://github.com/user-attachments/assets/49c791da-3430-4455-9f6a-db10623d1243" />

이어서 `conda create -n tihw python=3.12` 명령어를 입력하여 새로운 가상환경 `tihw`를 생성하였으며,

<img width="569" height="487" alt="image" src="https://github.com/user-attachments/assets/ae33ad65-0823-4476-85fb-dcaf4073fb43" />

<img width="569" height="393" alt="image" src="https://github.com/user-attachments/assets/87e3b1f6-6c5a-42c1-b47f-c2a94a4c1ff1" />

`conda activate tihw` 명령어를 통해 해당 가상환경을 활성화하여 터미널 프롬프트가 `(base)`에서 `(tihw)`로 전환된 것을 확인하였다.

<img width="569" height="96" alt="image" src="https://github.com/user-attachments/assets/4fd9fc7d-3fdb-4963-93f9-958e540493ba" />

복제가 완료된 후 `cd pytorch-image-models` 명령어로 프로젝트 최상단 경로로 이동하였으며,

<img width="569" height="48" alt="image" src="https://github.com/user-attachments/assets/13052d5a-1925-45eb-9a11-5e2650a2aa42" />

`pip install -r requirements.txt` 명령어를 실행하여 `torch`, `torchvision`, `pyyaml`, `huggingface_hub`, `safetensors`, `numpy` 등 기본 필수 패키지를 일괄 설치하였다.

<img width="569" height="300" alt="image" src="https://github.com/user-attachments/assets/441e4f10-9624-446c-b477-aa4abf6faaa6" />

이후 `inference.py` 실행 과정에서 `ModuleNotFoundError: No module named 'pandas'` 오류가 발생하는 것을 확인하고

<img width="569" height="67" alt="image" src="https://github.com/user-attachments/assets/3cebcb97-475a-413c-9f83-de4230b8cb33" />

`pip install pandas` 명령어로 누락된 라이브러리를 추가 설치하여 실행 환경을 완성하였다.

<img width="569" height="117" alt="image" src="https://github.com/user-attachments/assets/e4faea36-76ca-4571-b7a7-f2a92d661a08" />

사전 테스트로 `resnet50` 모델을 실행하여 기존 샘플 이미지 2장(`img1.JPEG`, `img2.jpg`)이 정상적으로 분류됨을 확인한 뒤,

<img width="569" height="291" alt="image" src="https://github.com/user-attachments/assets/19ddc04e-5d49-40a4-9817-a20dde5107b2" />

<img width="569" height="295" alt="image" src="https://github.com/user-attachments/assets/697023f8-cd51-4b77-9953-42890782cd34" />

ImageNet 1,000개 객체 목록에 포함된 새로운 이미지 5장을 수집하여 `images` 폴더에 추가하였다. 준비된 이미지에 대해 `python inference.py --data-dir ./images --model mobilenetv3_large_100 --pretrained --device cpu --topk 5 --workers 0 --batch-size 1` 명령어를 실행하여 사전 학습된 `mobilenetv3_large_100` 모델(파라미터 수: 5,483,032개)의 추론 결과를 도출하였다.

<img width="569" height="232" alt="image" src="https://github.com/user-attachments/assets/5fbd482e-5100-451a-b711-5b3ee32f2f08" />

<img width="569" height="331" alt="image" src="https://github.com/user-attachments/assets/90b7cbf5-3bb0-4f69-be21-ff07b08d4c67" />

<img width="569" height="336" alt="image" src="https://github.com/user-attachments/assets/fe5e161c-2845-43b5-bb61-c17350fecb3e" />

분류 실행 결과, `mobilenetv3_large_100` 모델은 새롭게 추가한 5개의 이미지 모두에 대해 1순위 예측 라벨을 실제 객체와 정확히 일치하게 분류하였다. 구체적인 파일별 예측 결과는 다음과 같다.

| 파일명 | 실제 객체 | 1순위 예측 라벨 (`label`) | 1순위 예측 확률 (`prob`) | 2순위 예측 라벨 | 
| :--- | :--- | :--- | :--- | :--- | 
| `image3.jpeg` | 로리키트 (무지개앵무) | `lorikeet` | `0.8759` (87.59%) | `macaw` (2.06%) | 
| `image4.jpg` | 거위 | `goose` | `0.9067` (90.67%) | `black swan` (1.55%) | 
| `image5.jpg` | 자카마르 | `jacamar` | `0.7689` (76.89%) | `bee eater` (22.78%) | 
| `image6.jpg` | 쿠칼 | `coucal` | `0.9758` (97.58%) | `robin` (0.28%) | 
| `image7.jpg` | 바다사자 | `sea lion` | `0.8935` (89.35%) | `Weimaraner` (0.72%) | 

세부 분석 결과, `image3.jpeg`는 `lorikeet`으로 약 87.59%(`0.8759195805`)의 높은 확률로 분류되었으며, `image4.jpg`는 `goose`로 약 90.67%(`0.9067266583`)의 확률을 기록하였다. `image5.jpg`의 경우 `jacamar`로 약 76.89%(`0.76885...`)의 1순위 확률을 보였는데, 2순위로 외형이 유사한 열대 조류인 `bee eater`가 약 22.78%(`0.227756694`)의 확률로 뒤를 이었다. 또한 `image6.jpg`는 `coucal`로 5개 이미지 중 가장 높은 약 97.58%(`0.9757684469`)의 신뢰도를 나타내었으며, `image7.jpg`는 `sea lion`으로 약 89.35%(`0.8935279846`)의 확률로 정확히 예측되었다.

## 4. 결과 고찰

이번 실습에서 사용한 주요 명령어들은 오픈소스 프로젝트를 체계적으로 배포하고 재현하는 기능을 수행한다. `conda create`와 `conda activate` 명령어는 시스템의 기본 파이썬 환경과 분리된 독립 공간을 제공하여 패키지 버전 충돌 문제를 원천적으로 차단하는 역할을 한다. `git clone`은 원격 GitHub 저장소의 소스코드를 로컬 환경으로 복제하며, `pip install -r requirements.txt`는 프로젝트 개발자가 명시한 필수 의존성 패키지 목록을 한 번에 설치해 실행 환경을 빠르게 재현하도록 돕는다. 또한 `inference.py` 실행 시 부여한 `--model mobilenetv3_large_100`과 `--pretrained` 는 경량화된 합성곱 신경망 기반 비전 인코더의 사전 학습 가중치를 자동으로 내려받아 추론에 적용하며, `--device cpu`, `--workers 0`, `--batch-size 1` 옵션은 GPU가 없는 CPU 환경에서도 메모리나 멀티프로세싱 충돌 없이 안정적으로 추론 결과를 출력하도록 한다.

실습을 진행하면서 여러 시행착오와 흥미로운 모델 특성을 확인하고 분석할 수 있었다. 첫째, `requirements.txt`에 명시된 패키지를 모두 설치했음에도 `inference.py` 실행 시 `ModuleNotFoundError: No module named 'pandas'` 오류가 발생하였다. 이는 오픈소스 저장소의 `requirements.txt`가 핵심 라이브러리 위주로 작성되어 일부 실행 스크립트의 의존성을 누락할 수 있음을 보여주며, 오류 메시지를 통해 누락된 `pandas` 패키지를 개별 설치함으로써 문제를 해결하였다. 두 번째로, 명령어 입력 시 옵션 기호 `-`의 인코딩 문제와 작업 경로(`C:\Users\jiny7\condahw`) 위치 혼선으로 인한 초기 오류를 프롬프트 경로 확인과 표준 하이픈 입력을 통해 바로잡았다.

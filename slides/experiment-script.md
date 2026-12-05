# Experiment and demo speaker notes

Allow about 1 minute 45 seconds of the eight-minute group talk. The English text below is one speaker’s part. Play the 33-second clip while speaking on slide 12.

| Draft slide | Time | Spoken script |
|---|---|---|
| 7 · Evaluation setup | 14 s | We tested two models on six benchmarks covering math, knowledge, and code. For each question, all methods see the same sixteen recorded responses in the same order. We measure accuracy and count only the output tokens consumed before each method stops. |
| 8 · Two comparisons | 16 s | We make two comparisons. First, at each of sixty token budgets, we take the best test accuracy each method reaches, then average across budgets. Separately, we choose a low-cost setting against a target within one percentage point of sixteen-sample voting, and evaluate it on held-out questions. |
| 9 · Reading the curves | 10 s | Read each chart vertically. At the same horizontal position, the methods have the same token budget. The higher line gives the better accuracy within that budget. |
| 10 · Results across tasks | 13 s | Across budgets, EGSC beats the strongest external baseline in eleven of twelve model and benchmark combinations, by one percentage point on average. The exception is Llama on OpenBookQA. |
| 11 · Cost at the selected setting | 12 s | At the selected settings, EGSC averages 62.71 percent accuracy while using 19.22 percent of the tokens spent on sixteen responses. Fixed-count voting uses 39.86 percent and averages 62.34 percent accuracy. |
| 12 · Play the embedded replay | 33 s | Here is one recorded math problem. We need the greatest common factor, plus eleven. The first response gives 143. The second gives 23. Even with one vote each, the model selects 23. It keeps sampling because the estimated gain still justifies the cost. The third response also gives 23, but the gain is still above the threshold. After the fourth, the gain falls to 0.0051, below 0.008. EGSC stops and submits 23. |
| Handoff | 4 s | Next, we test which parts of that decision matter most. |

## Recording and replay

12번에서 슬라이드 쇼 모드로 동영상을 클릭한다. 자동 재생 환경이 다르면 같은 폴더의 demo/egsc.mp4를 열어 녹화한다. 직접 일시 정지하거나 처음부터 시연하려면 demo/egsc.html을 브라우저로 연다. 영상에는 내레이션이 없으므로 발표자가 직접 말하며 녹음한다.

네 풀이의 생성 토큰을 원래 순서대로 가속 재생한다. 표에는 각 풀이를 다 읽은 뒤에만 결과를 추가한다. 토큰 비용에는 답 추출에 사용한 출력도 포함한다. 첫 번째 풀이에서는 최소 두 풀이를 관찰해야 하므로 계속한다. 화면에 표시한 이득은 각 후보 예측 길이에서 오답을 고칠 확률과 정답을 놓칠 확률의 차이를 예상 추가 토큰 수로 나누고, 학습 풀이 한 개의 평균 토큰 수를 곱한 값 중 최댓값이다. 이 사례에서는 매 시점에 한 개 더 보는 예측이 최대였다.

## Evidence for the recording

The clip uses test question reasc_math500_39aaa57c8eefc75d from the released Qwen2.5-7B MATH500 bank. The responses, token order, extracted answers and costs come from that bank. The selector and transition weights come from the final study. The threshold of 0.008 was selected on the opposite test fold. Replaying the full 500-question cell reproduced the published 78.8% accuracy and 3.384 mean responses. This example was chosen to show a change in the selected answer and a later stop. [Cell results](../results/final/cells/qwen7b_math.json) · [Public response bank](https://huggingface.co/datasets/Ever2after/PGM-artifacts)

The talk reports the final EGSC study on two models and six benchmarks. The earlier expected-gain branch studies a fixed 16-response horizon. The separate P1 branch evaluates alternative probability models and training objectives on nine cells. The 11-of-12 claim compares EGSC with external baselines in the final study. [Final study](../results/final/README.md) · [Earlier stopping experiment](https://github.com/JiH00nKw0n/PGM/tree/research/expected-gain-stopping) · [P1 results](https://github.com/psyong03/PGM/tree/codex/p1-release/results/p1_brier)

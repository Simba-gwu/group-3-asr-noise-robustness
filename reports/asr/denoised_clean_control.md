# Denoised-clean control

Does the denoiser (noisereduce spectral gating, same settings as the denoised-noisy condition) hurt recognition when there is no noise? Each model transcribed the denoised version of every clean recording; the table compares it with the original clean recording on the same utterances.

95% intervals: paired bootstrap over utterances, 2,000 replicates, seed 6312. Change = denoised clean - clean, in percentage points (pp); positive means denoising hurt.

## Test set (main result)

| Model | Metric | Clean | Denoised clean | Change [95% CI] | Utterances worse / better / same |
|---|---|---|---|---|---|
| Whisper-small | WER | 3.36% | 3.42% | +0.06 pp [-0.20 pp, +0.32 pp] | 14 / 12 / 274 |
| Whisper-small | CER | 1.16% | 1.11% | -0.05 pp [-0.26 pp, +0.11 pp] |  |
| Wav2Vec2-base-960h | WER | 3.54% | 3.85% | +0.30 pp [+0.03 pp, +0.61 pp] | 36 / 20 / 244 |
| Wav2Vec2-base-960h | CER | 1.00% | 1.04% | +0.04 pp [-0.04 pp, +0.12 pp] |  |

## Dev set (consistency check only)

| Model | Metric | Clean | Denoised clean | Change [95% CI] | Utterances worse / better / same |
|---|---|---|---|---|---|
| Whisper-small | WER | 3.23% | 3.42% | +0.19 pp [-0.20 pp, +0.62 pp] | 5 / 2 / 93 |
| Whisper-small | CER | 0.88% | 1.03% | +0.14 pp [+0.01 pp, +0.30 pp] |  |
| Wav2Vec2-base-960h | WER | 2.61% | 2.99% | +0.38 pp [-0.04 pp, +0.82 pp] | 9 / 4 / 87 |
| Wav2Vec2-base-960h | CER | 0.73% | 0.79% | +0.06 pp [-0.06 pp, +0.19 pp] |  |

## Test utterances most affected by denoising

Listen to these first: `data/raw/...` (clean) against `data/denoised/clean/test/<utt_id>.wav`.

**Whisper-small**

| Utterance | Extra word errors | Clean transcript | Denoised clean transcript |
|---|---|---|---|
| `2961-961-0003` | +3 | I will, if Timmy has approves. I approve. | I will, if to me as a proof. I approve. |
| `5142-33396-0037` | +2 | Hawke and there shall be your constant companion, friend farmer. | Hawke and Nash will be your constant companion, friend, farmer. |
| `237-134493-0015` | +2 | There was something individual about the great farm, a most unusual trimness and care for detail. | There was something individual about the Great Farm, a most unusual trim- ness and care for detail. |
| `1221-135767-0013` | +2 | Lifting the iron hammer that hung at the portal, Hester Prynne gave a summons which was answered by one of the governor's bond-servants, a free-born Englishman, but now a seven-year slave. | Lifting the iron hammer that hung at the portal, Hester Prynne gave a summons which was answered by one of the governor's bond servants, a freeborn Englishman, but now a seven-year slave. |
| `8555-284449-0000` | +2 | So they were quite willing to obey the orders of their girl queen, and in a short time the blast of trumpets and roll of drums and clashing of cymbals told Trot and Cat and Bill that the blue bands had assembled before the palace. | So they were quite willing to obey the orders of their girl queen, and in a short time the blast of trumpets and roll of drums and clashing of cymbals told Trott and Cattenbill that the blue bands had assembled before the palace. |

**Wav2Vec2-base-960h**

| Utterance | Extra word errors | Clean transcript | Denoised clean transcript |
|---|---|---|---|
| `4992-41806-0011` | +4 | MOTHER CARREY POURED COFFEE NANCY CHOCOLATE AND THE OTHERS HELP SERVE THE SANDWICHES AND CAKE DOUGHNUTS AND TARTS | MOTHER CARRYPOURED COFFEE NANCY CHOCOLATE AND THE OTHER HELP SERVED THE SANDWICHES AND CAKE DOUGHNUTS AND TARNTS |
| `5142-33396-0009` | +2 | THERE STAND SO I SAID AND GLARE AND HISS AT MY FOES | THERE STANDSO I SAID AND GLARE AND HISS AT MY FOES |
| `121-127105-0001` | +2 | SOMEONE ELSE TOLD A STORY NOT PARTICULARLY EFFECTIVE WHICH I SAW HE WAS NOT FOLLOWING | SOME ONE ELSE TOLD A STORY NOT PARTICULARLY EFFECTIVE WHICH I SAW HE WAS NOT FOLLOWING |
| `2961-960-0004` | +2 | THERE IS NO DANGER OF THE MODERN COMMENTATORS ON DATIMEAS FALLING INTO THE ABSURDITIES OF THE NEO PLATINISTS | THERE IS NO DANGER OF THE MODERN COMMENTATORS OF DE TIMEAS FALLING INTO THE ABSURDITIES OF THE NEOPLATINISTS |
| `6930-76324-0028` | +2 | WELL I AM CONVINCED THAT THE BOARDED UPHOUSE MYSTERY HAPPENED NOT EARLIER THAN APRIL SIXTEENTH EIGHTEEN SIXTY ONE AND PROBABLY NOT MUCH LATER | WELL IAM CONVINCED THAT THE BOARDED UPHOUSE MYSTERY HAPPENED NOT EARLIER THAN APRIL SIXTEENTH EIGHTEEN SIXTY ONE AND PROBABLY NOT MUCH LATER |

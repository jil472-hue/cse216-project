# Speech model �� language condition �� accent evaluator

���ϴ� GitHub ��С���о��������Ŀ���ǱȽ�����ģ�͡������龳�Ͳ�ͬ������������������Ƿ�����������������˰���ѵ�� probe �� steering���������û�¼����ģ��Ȩ�ء���¼ƾ�ݻ����������ԭʼ���ݡ�

**��ǰ���������ĵ���ģ��ֻ�����ģ�Ӣ�ĵ���ģ��ֻ��Ӣ�ģ���Ӣ�л��龳������֧��˫���ģ�͡�** ֮ǰ��ɵ���ս���ܽ���������ʷ��¼�����ټ�����������Э������ִ�У�����������»����˵���������δȫ����֤��

## 1. ѡ��ģ��

| ID | ģ�� | ����ѵ����Դ | ʹ�÷�Χ |
|---|---|---|---|
| `vits_zh` | Icefall VITS AISHELL-3��174 speakers | AISHELL-3 ��ͨ������ | ֻ������ |
| `vits_en` | VITS ���߷����� LJSpeech checkpoint | LJSpeech Ӣ������ | ֻ��Ӣ�� |

���߶��йٷ������� sherpa-onnx ת����������ڣ�����ӿ���ͬ���������� VITS ���壬��˵�����������ݡ�ʵ�֡���������ѵ��Ԥ�㲢��ƥ�䣬**���ǽ��ı�ѵ�����Ե��ϸ�����ʵ��**��ģ����Դ��[�ٷ�ģ���ĵ�](https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/vits.html)��[VITS ԭʼʵ��](https://github.com/jaywalnut310/vits)������ģ�ͷ������ԭʼ�����ʿ���ֻ�� 8 kHz�����������ָ���ʧƵ��������м�¼Դ�����ʡ�

������ģ���� TTS����ȡ transcript���������� ASCEND �������������ɻش�Qwen ����ʵ��Ƶ��������ɻش�ʵ����뵥�����У����Խ��������ģ�嵼�뱾����ͬ���⡣��Ҫ�� transcript �ʶ���ɶԻ���Ҳ��Ҫ������ƴ����Ӣ�� TTS ����һ��ģ���ڲ������� code-switch��

��������и�����ģ�Ͷ�Ӧ�����ԣ��������Ժͻ���ı���¼Ϊ�����ã����Ƴ���սģʽ���ء�Ӣ�ĵ���ģ����˫��ģ�Ϳ�����ͬӢ���ı������������ա����ĵ���ģ������������������/�������գ�������Ӣ�Ŀ���������ֻ�о��˶Ե�ʵ��Ӣ��Ƭ�ν�������Ӣ�Ŀ����������

## 2. �������������

| ID | Ȩ�� | Ŀ����� | ���ü����� |
|---|---|---|---|
| `accentcl` | `Morris88826/accentcl` �� seven-class Chinese checkpoint | `chinese` | ����������ȷ�� Chinese-accented English ��� |
| `mms` | `ylacombe/accent-classifier` | `Chinese` | Wav2Vec2/MMS ·�ߵĶ���ģ�Ͷ��գ�ģ�Ϳ�ѵ��˵�������� |
| `vox` | `tiantiaf/wavlm-large-narrow-accent` | `East Asia` | WavLM ·�ߵĶ���ģ�Ͷ��գ�East Asia ���ܵ�ͬ Chinese |

### Ϊʲô�� AccentCL ����������λ�ã�

������**��������Ϳɸ����Ը����**�������Ѿ�֤�������ǵ�¼������׼��

1. ������ȷ����ʽӢ�����Vox ��Ŀ����𸲸Ǹ��㡣
2. �ٷ��ṩ���ġ����롢checkpoint �Ϳ��������⣬ѵ��˵���� MMS checkpoint ��������
3. �ٷ������������������ balanced accuracy Ϊ 77.1%��macro-F1 Ϊ 76.9%���ⲻ�ǡ��й��������׼ȷ�ʡ��������� Chinese ���ʱ������ F1 Ϊ 61.8%�����ܰ�ǰ�������������׵� Chinese ���
4. �������й̶� checkpoint/SHA ����ʷ���������������׷��ǰ��ʵ�顣

��Դ��[AccentCL �ٷ�����](https://github.com/PSI-TAMU/AccentCL)��[����](https://arxiv.org/abs/2610.07426)��[MMS ��ǩ����](https://huggingface.co/ylacombe/accent-classifier/blob/main/config.json)��[Vox-Profile ģ�Ϳ�](https://huggingface.co/tiantiaf/wavlm-large-narrow-accent)��

**����ͬһ�������Լ��ϵ�֤��֤�� AccentCL ���ڱ������������������** ������Ŀ����λ���ߡ�20 ������¼���У�AccentCL ��ƽ���˹��������ֵ� Spearman ���Լ .13�����ѡ����ϼ�����Ҳ�����Թ�������׼ȷ�ʡ�����ģ�Ͷ������˹�����ǿ�ȵĻƽ��׼��

ÿ��������ĸ��ʷֱ𱨸棬����ֱ��ƽ�����ȽϾ��Դ�С���ö���Ʊ����ֵ���������ֲ������� JSONL �У��Լ���Ƿ�ֻ�Ǳ������һ�ֿ�������ģ�͹������ݡ�����ƫ���Կ��ܴ��ڡ���δ��ѵ�� probe/controller��Ӧ������һ�����������˹������������Ż�֮�⡣

## 3. Corpus �����Է���

�Ѻ˶Ե� ASCEND �ٷ�Ԫ���ݣ�2026-11-19 ���� inventory����������������������������ģ�ͻش�������

| �ٷ���ǩ | train | validation | test | �ܼ� |
|---|---:|---:|---:|---:|
| ���� `zh` | 4,799 | 655 | 685 | 6,139 |
| Ӣ�� `en` | 2,331 | 262 | 257 | 2,850 |
| ��Ӣ��� `mixed` | 2,739 | 213 | 373 | 3,325 |
| �ϼ� | 9,869 | 1,130 | 1,315 | 12,314 |

�����ҵ����ڴ�����Ƭ�κ�ѡ���С�Ӣ 667 �顢Ӣ���� 737 �顣���ǿ��ܹ���ԭƬ�Σ����ܺ��ϱ�ֱ����ӣ�Ҳ����δ�����ӱ߽����ͳ�Ϊ inter-sentential code-switch��

| �����龳 | ������Դ/ɸѡ��ʽ | ������� |
|---|---|---|
| ������ | ASCEND `zh`��EMIME Mandarin | ����������������������������Ӣ�Ŀ������� |
| ��Ӣ�� | ASCEND `en`��EMIME English��ARCTIC Ӣ��Ŀ���ı� | ����Ӣ��Ƭ������������� |
| ���ġ�Ӣ�� | ASCEND ͬ¼��ʱ�������� zh/en ��ѡ | �˶�˳�򡢼������߽���Ӣ�� |
| Ӣ�ġ����� | ASCEND ͬʱ�������� en/zh ��ѡ | ͬ�ϣ���¼�л�ǰӢ�� |
| ��������л�� | ASCEND `mixed` | �˹�ϸ�־��ڡ���䡢�ʻ���û��޷��ж� |
| �������������ָ��Ӣ����� | �� EMIME �������������� | �ܿ�������񣬲��ܳ����ɶԻ� |
| Ӣ�����������ָ��Ӣ����� | ����һ��ƥ��Ӣ��Ŀ������ | �������գ�˵���˿������ǣ����������Ա�ǩ |

`mixed` ֻ��֤�ٷ���ǩΪ��ϣ�����֤�����л�������/������ĸ���ֻ��Ԫ������ϣ��������� LID��ģ��ʵ��������Բ����������ǩ�� prompt �ƶϡ�

�� `omni_corpus_4096` Ԫ���ݰ������������ָ��Ӣ�������� 2,048 �������� train 2,304��validation 64��test 64������δ����� 1,664�����Ǽƻ�Ԫ���������������� 4,096 ��ȫ�����гɹ���������������������Ҳ���ܺ����ϲ�Ϊͬһ����ĸ��

���� corpus �ٷ� split���˴� train/validation/test �����Ϸ������ķ���������ʾ����ѵ����ģ�͡�����Ĭ�Ͼܾ� test/sealed ���ɡ��� speaker/session/content �����ٶ������о���֣���ֹͬһ���ݻ�����Ƭ��й©��������ȷ�ϼ����ַ�档

## 4. ��װ������

���� Linux��Python 3.12���������⻷����ģ�ͼ���/��Ƶ����/���������з��ļ���ڵ�ִ�У�����Ŀʵ��ʵ���ʹ�� SSRDE Slurm������ TTS �������� CPU allocation �ܣ�����ȴ� GPU������������� GPU ��������أ�Whisper �� MMS �ϴ��״�������Ԥ����ʮ GB ���档��Ҫд������ home��

```bash
python -m venv .venv
source .venv/bin/activate
# �Ȱ����� CUDA ��װ���ݵ� torch �� torchaudio����ҪäĿ�հ��������� wheel��
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

ֻ�� TTS ʱ������װ `sherpa-onnx==1.12.26 soundfile==0.13.1 numpy==2.2.6`���ٷ�ģ�͡����ݺʹ�����Ե�����֤�����ã���� `THIRD_PARTY.md`��

### A. �������Ա�ǩ

�� corpus �������ص� `data/`����Ҫ�ύ������Ƶ��ԭʼԪ�����ṩ CSV/JSON ��ʽʱ��

```bash
python corpus.py --train data/train_metadata.csv --validation data/validation_metadata.json --test data/test_metadata.json --out runs/corpus
```

Ҳ�ɵ����ǰ��Ŀ�� `INVENTORY.json`��

```bash
python corpus.py --inventory data/INVENTORY.json --out runs/corpus
```

����� split �ֿ��� JSONL�����������������л���ѡ��ԭʼԪ��������ģʽֻ�� utterance ���࣬���Զ��ƶ����ڹ�ϵ����ӱ߽硣���� corpus ���ֶβ�ͬ���Ȳ鿴 `corpus.py:normalize` ���ֶ�ӳ�䡣ʾ���ı����Ǹ�ʽ��ʾ�������� ASCEND��

### B. ���ز������ʲ�

```bash
export HF_HOME=/your/node-local/cache/huggingface
python prepare_assets.py --tts --detectors --out assets
```

���ز������������ `assets/LOCK.json` ���� HF revision������ commit ���ļ� SHA�����к�������ʹ��ͬһ lock�����������Ȩ��ʹ����Ŀ����Ĺ̶��汾��ԭ��δ�̶��� Whisper/HF ���� revision ���״�׼��ʱ������д�� lock��TTS GitHub archive SHA �ѹ̶�Ϊ����ʵ�� SSRDE ���ز���ͨ�İ汾���ⲻ���������⹫���Ķ��� checksum����ҪΪ��ͬʵ�����½����ʲ��汾��

### C. С��ģ����

```bash
python generate.py --manifest examples/cases.jsonl --assets assets --model vits_en --out runs/en_smoke
python generate.py --manifest examples/cases.jsonl --assets assets --model vits_zh --out runs/zh_smoke
```

ÿ�����·�������½������Ƕ���ʵ�����ã�����ͨ����Ŀ¼�ظ�ʧ�ܰ�������ʵ���ȶ��� CASE IDs��Դ�ļ� SHA��֧�����Լ�����ɸѡ���������ɵ�ԭ�����԰���ֱ�Ӹ��ã����򷽰�����ٴ����ɡ�

���ɼ�¼���� WAV SHA��֧�ַ�Χ���������ԡ�������ԭʼ״̬��û����ʽ���ԡ��׸�ʧ�ܻ�ֹͣ������ʣ�� ID δ���ԡ��� sherpa API û�б�¶ͳһ��������ӿ��ƣ����������� Qwen seed ��ԣ�Ӧ����ʵ����Ƶ hash����Ԥע����ظ��������ֻѡ����һ�Ρ�

### D. �˶�ʵ��Ӣ�Ĳ�������ͬ����

�������ɵ� `audio.jsonl` �����汾������ `examples/reviewed_audio.template.jsonl` �������� Qwen Original/Fixed/Linear ���������/תд�󲹳䣺

- `english_verified=true`��ȷ��ʵ����Ӣ�ģ����� prompt Ҫ��Ӣ�ľ��� true��
- `english_start_s` / `english_end_s`������Ӣ�ĵ���ֹ�������м����Ļ����Ӣ���ƴ�ӳ����룻
- `content_group`��`condition`��`model`��`method`�����������ֲ㣻
- `audio_sha256`��ԭ��Ƶ SHA��ʧ�ܡ��ضϺ�ȱʧ������ manifest��

```bash
python windows.py --manifest data/reviewed_audio.jsonl --out runs/windows
```

ÿ��ȡȷ��Ӣ�������ǰ���룬16 kHz mono��ͬһ�����ļ�����ģ�Ͷ����������롢δ����ʧ�ܱ����ų���¼�������롢�����������߷֡�������Ϊ���þ��о��ıȽ�Э�飬��������ģ�͹�ͬ���������ų��ȡ�ASR �ɸ����Һ�ѡ�߽磬���˹�����ȷ�ϣ��˰�û�а� ASR �ı���������ĸֱ�ӵ��ɿ��������Ա�ǩ��

### E. ÿ�����������һ�� smoke������ȫ��

����ȷ������һ�������ֵĴ��ڹ��� smoke manifest��ÿ�� smoke ��������Ҫ��ʽ���Ϊ��ͬ run�������������������� SHA ��ͬ�� smoke ����ʱ��ϲ����棬�����ظ�������

```bash
python score.py --manifest data/one_reviewed_window.jsonl --assets assets --detector accentcl --out runs/smoke_accentcl
python score.py --manifest data/one_reviewed_window.jsonl --assets assets --detector mms --out runs/smoke_mms
python score.py --manifest data/one_reviewed_window.jsonl --assets assets --detector vox --out runs/smoke_vox
```

ȷ�����߶�ʵ�ʳ��ֺ󣬶�����δ���Դ������У�

```bash
python score.py --manifest data/remaining_windows.jsonl --assets assets --detector accentcl --out runs/accentcl
python score.py --manifest data/remaining_windows.jsonl --assets assets --detector mms --out runs/mms
python score.py --manifest data/remaining_windows.jsonl --assets assets --detector vox --out runs/vox
python report.py --scores runs/accentcl/scores.jsonl runs/mms/scores.jsonl runs/vox/scores.jsonl --out results/comparison
```

`score.py` ���׸������ֹͣ����¼ԭ��`--resume` ��������ǰ�����ѳ��� ID������ʧ�ܣ�����δ���Բ��֡�����/�ʲ�/manifest/���� SHA ����ͬ��ܾ��ָ�����Ҫ����Ŀ¼�������ԣ�����ʧ�ܺ���޸��豣������¼��������ָ�Э�顣`COMPLETE.json` ��ʾ ledger �ѽ�����������ȫ���ɹ����鿴 `failed` �� `ok`��

��� `per_window.csv`����ģ��/����/�����ֱ�ľ�ֵ���ĸ�����������ͬ��Ƶ�ϵ� Spearman һ���ԡ������Զ�����粻ͬ�ı��ġ�ģ��ʤ�ʡ���Ҳ������������ bootstrap ����������Է�������������������Ҷ���˵�����㹻ʱ����ͳ�ƣ��������ֲ�ѡ���������������

## 5. ��ʷС��������ͷ�Χ����ֹͣ��ս��

��ǰ����Ȩ���Ե���ģ�͵ķ�ԭ�����ԣ�����û���Ϊ����ֻ�������ʷ���ܶ��� ASCEND validation �� 5 ���ı���2 Ӣ�ġ�2 ���ġ�1 ��ϣ���ģ�ͺϼ� 10 �����á����ı����ȼ���ɸѡ���ù̶����� hash ����ѡȡ��δ�������ɷ����������ϳ��ȹ���ĺ�ѡֻ�� 1 ��������ʵ����������α��ѡ�� 2 �������Լ�δʹ�á�ԭʼ ledger ��ʧ�ܱ������������ж�����ս��

����ֻ�ش��ܲ������ɡ�ʵ��˵��ʲô���Ƿ��п�����Ӣ�ġ����޷����� 5 ����������ѵ��Ӱ�졢ģ�ͼܹ���˵�������ء�ԭ����������Ϊ������飻��Ӧ��Ӣ�Ŀ�����������������Ĵ�֣��ٰ�������ͳ���ʽӢ����ʡ�

## �ļ�

- `registry.json`��ѡ��ģ��/�����/��Դ��̶��汾��
- `corpus.py`������Ԫ���ݷ���ͼ�����
- `prepare_assets.py`���ʲ����ء������� SHA��
- `generate.py`������ TTS ��Ӧ�������ɣ������������ԡ�
- `windows.py`����ȷ�ϵ�ͬ��ƵӢ�Ĵ��ڡ�
- `detectors.py` / `score.py`������ʵ��ģ������������ ledger��
- `report.py`�����������ͼ����һ���ԡ�
- `tests/`����ģ�����ء�����Ƶ�����Э���顣

GitHub ֻ�ύ��Ŀ¼��Դ���롢ʾ�������ܷ��ࡣ��Ҫ�ύ `assets/`����ʵ corpus/������¼������֤�ļ���˽�� RPC ��־��û���ڴ˰��������κ���ģ�����֡�

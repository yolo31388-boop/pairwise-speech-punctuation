# pairwise-speech-punctuation

## 领域

应用开发

## 主题

语音输入断句与标点

## 说明

断句按停顿阈值、插入按音频时序、标点按用户修改保留。

## 目录

- `ai/__init__.py`
- `ai/speechpunct.py`：15 个待实现函数，当前全部抛出 `NotImplementedError`
- `tests/test_speechpunct.py`：15 个参数化用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

初始状态：15 个用例全部失败。

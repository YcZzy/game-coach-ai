"""语音模块导出。"""

from voice.tts_client import TtsClient
from voice.vad_asr import VoiceInputController

__all__ = ["TtsClient", "VoiceInputController"]

"""стабильный softmax и декодирование буквы"""

import numpy as np


def softmax(logits):
    """вероятности без переполнения: сначала вычитаем максимум"""
    logits = np.asarray(logits, dtype=np.float32)
    shifted = np.exp(logits - logits.max())
    return shifted / shifted.sum()


def decode(logits, alphabet):
    """буква и её вероятность"""
    probabilities = softmax(logits)
    index = int(probabilities.argmax())
    return alphabet[index], float(probabilities[index])

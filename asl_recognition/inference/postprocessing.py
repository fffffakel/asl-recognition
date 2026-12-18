"""выбор буквы по ответам модели"""

import numpy as np


def softmax(logits):
    """превращает числа в вероятности"""
    logits = np.asarray(logits, dtype=np.float32)
    shifted = np.exp(logits - logits.max())
    return shifted / shifted.sum()


def decode(logits, alphabet):
    """выбирает самую вероятную букву"""
    probabilities = softmax(logits)
    index = int(probabilities.argmax())
    return alphabet[index], float(probabilities[index])

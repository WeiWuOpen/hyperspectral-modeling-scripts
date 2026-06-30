from transformer_model import TransformerClassifier
from bilstm_model import LSTMClassifier
from cnn_model import CNNClassifier

def get_model(model_type, **kwargs):

    if model_type.lower() == 'transformer':
        return TransformerClassifier(**kwargs)
    elif model_type.lower() == 'bilstm':
        return LSTMClassifier(**kwargs)
    elif model_type.lower() == 'cnn':
        return CNNClassifier(**kwargs)
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")

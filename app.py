from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import os

# Criar aplicação Flask
app = Flask(__name__)

# Pasta uploads
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Carregar modelo treinado
model = tf.keras.models.load_model('modelo_cifar10.h5')

# Classes do CIFAR-10
class_names = [
    'avião',
    'automóvel',
    'pássaro',
    'gato',
    'cervo',
    'cachorro',
    'sapo',
    'cavalo',
    'navio',
    'caminhão'
]

# Função de previsão
def prever_imagem(caminho_imagem):

    # Carregar imagem
    img = image.load_img(caminho_imagem, target_size=(32, 32))

    # Converter imagem para array
    img_array = image.img_to_array(img)

    # Adicionar dimensão
    img_array = np.expand_dims(img_array, axis=0)

    # Normalização
    img_array = img_array / 255.0

    # Fazer previsão
    prediction = model.predict(img_array)

    # Pegar classe com maior probabilidade
    predicted_class = np.argmax(prediction)

    # Nome da classe
    predicted_label = class_names[predicted_class]

    # Confiança
    confianca = float(np.max(prediction))

    return predicted_label, confianca


# Rota inicial
@app.route('/')
def home():
    return "API de reconhecimento funcionando!"


# Rota de previsão
@app.route('/predict', methods=['POST'])
def predict():

    # Verificar envio
    if 'file' not in request.files:
        return jsonify({
            'erro': 'Nenhuma imagem enviada'
        })

    file = request.files['file']

    # Caminho da imagem
    caminho_imagem = os.path.join(UPLOAD_FOLDER, file.filename)

    # Salvar imagem
    file.save(caminho_imagem)

    # Fazer previsão
    classe, confianca = prever_imagem(caminho_imagem)

    # Retornar JSON
    return jsonify({
        'classe_prevista': classe,
        'confianca': round(confianca * 100, 2)
    })


# Executar API
if __name__ == '__main__':
    app.run(debug=True)
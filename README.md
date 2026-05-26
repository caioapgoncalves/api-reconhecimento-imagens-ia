# 🧠 API de Reconhecimento de Imagens com TensorFlow e Flask

Projeto desenvolvido utilizando Deep Learning com TensorFlow e uma API REST criada com Flask para reconhecimento de imagens utilizando o dataset CIFAR-10.

---

# 📌 Sobre o Projeto

Este projeto utiliza uma Rede Neural Convolucional (CNN) treinada com o dataset CIFAR-10 para reconhecer imagens e classificá-las em 10 categorias diferentes.

Após o treinamento do modelo, foi criada uma API REST em Python utilizando Flask para permitir o envio de imagens e o retorno da previsão da inteligência artificial em formato JSON.

---

# 🚀 Tecnologias Utilizadas

- Python
- TensorFlow / Keras
- Flask
- NumPy
- Pillow
- Postman
- VS Code

---

# 🧠 Classes Reconhecidas

O modelo consegue identificar:

- Avião
- Automóvel
- Pássaro
- Gato
- Cervo
- Cachorro
- Sapo
- Cavalo
- Navio
- Caminhão

---

# 🏗️ Estrutura do Projeto

```bash
projeto-api/
│
├── app.py
├── treinar_modelo.py
├── modelo_cifar10.h5
├── uploads/
└── README.md
```

---

# ⚙️ Funcionamento do Sistema

O funcionamento da aplicação ocorre da seguinte maneira:

1. O usuário envia uma imagem para a API
2. O Flask recebe a imagem
3. A imagem é processada e redimensionada
4. O TensorFlow utiliza o modelo treinado
5. A CNN realiza a previsão
6. A API retorna a classe prevista em JSON

---

# 🧪 Treinamento do Modelo

O modelo foi treinado utilizando o dataset CIFAR-10 disponível no TensorFlow.

## Arquitetura utilizada:

- Conv2D
- MaxPooling2D
- Flatten
- Dense
- Softmax

---

# ▶️ Como Executar o Projeto

## 1. Clonar o repositório

```bash
git clone URL_DO_REPOSITORIO
```

---

## 2. Instalar dependências

```bash
pip install flask tensorflow numpy pillow
```

---

## 3. Treinar o modelo

```bash
python treinar_modelo.py
```

---

## 4. Executar a API

```bash
python app.py
```

---

# 🌐 Endpoints da API

## Rota principal

```http
GET /
```

### Resposta

```json
API de reconhecimento funcionando!
```

---

## Rota de previsão

```http
POST /predict
```

### Envio

- multipart/form-data
- campo: `file`

### Resposta

```json
{
  "classe_prevista": "gato",
  "confianca": 97.12
}
```

---

# 🧪 Testes da API

Os testes da API foram realizados utilizando o Postman para envio das imagens via requisição HTTP POST.

---

# 📷 Exemplo do Fluxo

```text
Imagem
   ↓
API Flask
   ↓
Modelo CNN (.h5)
   ↓
TensorFlow
   ↓
Classe prevista
   ↓
JSON
```

---

# 📚 Conceitos Aplicados

- Inteligência Artificial
- Deep Learning
- Redes Neurais Convolucionais (CNN)
- Visão Computacional
- APIs REST
- Processamento de Imagens

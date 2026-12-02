# Classificação de Sinais de Trânsito com Redes Neuronais Convolucionais (CNN)

Aplicação desenvolvida em **Python** no âmbito de **Inteligência Computacional**, capaz de identificar e classificar imagens de sinais de trânsito (10 classes distintas do dataset GTSRB — *German Traffic Sign Recognition Benchmark*) através de técnicas de *Deep Learning* e algoritmos de otimização inspirados na natureza.

## Funcionalidades e Arquitetura

* **Classificação de Imagens:** Submissão de fotografias de sinais de trânsito com previsão automática da respetiva classe e grau de confiança.
* **Modelo de Deep Learning:** Arquitetura de Rede Neuronal Convolucional (**CNN**) construída e treinada com **TensorFlow / Keras** para extração de características visuais e reconhecimento de padrões.
* **Otimização de Hiperparâmetros:** Utilização de algoritmos meta-heurísticos de inteligência de enxame — **PSO** (*Particle Swarm Optimization*) e **GWO** (*Grey Wolf Optimizer*) — para afinação e melhoria de desempenho do modelo.
* **Pré-processamento de Dados:** Redimensionamento, normalização de pixéis e preparação das 10 classes do conjunto de dados GTSRB.

## Tecnologias Utilizadas
* **Linguagem:** Python
* **Machine Learning & Visão por Computador:** TensorFlow, Keras, NumPy, OpenCV / Pillow
* **Otimização Meta-heurística:** SwarmPackagePy (PSO, GWO)

## Como Executar

1. Clonar o repositório:
   ```bash
   git clone [https://github.com/guilhermeduart/NOME-DO-REPOSITORIO.git](https://github.com/guilhermeduart/NOME-DO-REPOSITORIO.git)
   cd NOME-DO-REPOSITORIO

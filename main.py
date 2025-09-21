import sys
import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# Passo 1
# Carregando modelo de dados Iris
iris = load_iris()
X = iris.data  # características: sépala e pétala
y = iris.target  # rótulos: espécies

# Passo 2
# Dividir em treino e teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Normalizar os dados
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Passo 3
# Modelo de rede neural simples
model = tf.keras.models.Sequential([
    tf.keras.layers.Dense(10, activation='relu', input_shape=(4,)),
    tf.keras.layers.Dense(10, activation='relu'),
    tf.keras.layers.Dense(3, activation='softmax')  # 3 classes de flores
])
# Compilar o modelo
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Passo 4
# Treinar o modelo
model.fit(X_train, y_train, epochs=1000, verbose=0)

# Passo 5
# Avaliar com dados de teste
loss, accuracy = model.evaluate(X_test, y_test)
print(f'Acurácia do modelo: {accuracy:.2f}')

# Passo 6
# Fazer previsões
predictions = model.predict(X_test)

# Mostrar as classes previstas
predicted_classes = tf.argmax(predictions, axis=1)
print("Previsões:", predicted_classes.numpy())

# Reverter a normalização dos dados de teste
X_test_original = scaler.inverse_transform(X_test)

# Mapear os nomes das espécies
species_names = iris.target_names
colors = ['red', 'green', 'blue']

# Criar o gráfico
plt.figure(figsize=(8, 6))
for i in range(3):
    plt.scatter(
        X_test_original[y_test == i, 0],  # comprimento da sépala
        X_test_original[y_test == i, 2],  # comprimento da pétala
        label=species_names[i],
        color=colors[i]
    )

plt.xlabel('Comprimento da Sépala (cm)')
plt.ylabel('Comprimento da Pétala (cm)')
plt.title('Visualização das Espécies de Iris')
plt.legend()
plt.grid(True)
#plt.show()
plt.savefig('grafico_iris.png')  # Salva o gráfico no mesmo diretório do script

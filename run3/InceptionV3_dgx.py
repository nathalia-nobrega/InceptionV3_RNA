#!/usr/bin/env python
# coding: utf-8

# # Transfer learning com a CNN InceptionV3
# 
# Lembretes do PP3:
# 
# 1. O treinamento deve ser superior a 50 épocas.
# 2. Deve haver validação durante o treinamento.
# 3. Os pesos finais do modelo obtido precisam ser salvos.
# 4. Devem ser utilizadas pelo menos duas estratégias para mitigação de overfitting.
# 5. É obrigatório acelerar o treinamento em hardware com GPU na arquitetura utilizada. (Isso aqui é mais pro DGX Spark, mas no Collab: Ambiente de execução -> em 'Acelerador de hardware', escolha alguma GPU)

# In[1]:


import os
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
from keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    fbeta_score,
    multilabel_confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.preprocessing import MultiLabelBinarizer
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from PIL import Image


# In[2]:


# TODO: verificar GPU disponível (mais para o DGX Spark)
import subprocess

gpus = tf.config.list_physical_devices("GPU")
print("TensorFlow:", tf.__version__, "| Keras:", keras.__version__)
print("GPUs:", gpus)
assert gpus, "Nenhuma GPU encontrada: o treino rodaria em CPU. Verifique o ambiente e os drivers."

try:
   for gpu in gpus:
    tf.config.set_logical_device_configuration(
        gpu, [tf.config.LogicalDeviceConfiguration(memory_limit=32768)]  # em MB
    )
except RuntimeError as e:
    print("GPU já inicializada:", e)

try:
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
except FileNotFoundError:
    print("comando nvidia-smi não encontrado")


# ## 1. Configuração

# In[3]:


# TODO: ajustar para onde os dados estão no DGX
DATA_ROOT = "planet-understanding-the-amazon-from-space/data"
IMAGES_DIR = f"{DATA_ROOT}/train-jpg"
LABELS_CSV = f"{DATA_ROOT}/train_v2.csv"
AUGMENTED_DIR = f"{DATA_ROOT}/augmented_data"

# Saídas do treino (pesos etc.)
OUTPUT_DIR = "outputs"

# hiperparâmetros (pode usar épocas pequenas só pra testar)


# ## 2. Dados
# Planet: Understanding the Amazon from Space.
# Link: https://www.kaggle.com/competitions/planet-understanding-the-amazon-from-space

# In[4]:


assert os.path.isdir(IMAGES_DIR), f"Pasta de imagens não encontrada: {IMAGES_DIR}"
assert os.path.isfile(LABELS_CSV), f"CSV não encontrado: {LABELS_CSV}"

print(len(os.listdir(IMAGES_DIR)), "arquivos em", IMAGES_DIR)
with open(LABELS_CSV) as f:
    print(f.readline().strip())
    print(f.readline().strip())


# In[5]:


# TODO: ler o CSV, converter as tags em vetor multi-hot (17 rótulos) e montar os datasets de treino/validação

# lendo o csv

df = pd.read_csv(LABELS_CSV)
df.head()

tags = df["tags"].str.split().tolist()

# multi-hot enconding

def multi_hot_codes(codes):
    o = np.zeros((len(mlb.classes_),),dtype=np.int64)
    for k in codes.split():
        o[enumeration[k]] = 1
    return o

mlb = MultiLabelBinarizer()
mlb.fit_transform(tags).astype(np.int64)

enumeration = {c: i for i, c in enumerate(mlb.classes_)}

df["multi_hot"] = df["tags"].transform(multi_hot_codes)
df.head()


# In[6]:


# TODO: Distriuição de classes

counts = df["tags"].str.split().explode().value_counts()

classes = []
values = []

for classe, value in counts.items():
    classes.append(classe)
    values.append(value)

plt.figure(figsize=(8, 6))
plt.barh(counts.index[::-1], counts.values[::-1], color="skyblue")
plt.xlabel("Quantidade de imagens")
plt.ylabel("Labels")
plt.title("Distribuição de labels")
plt.tight_layout()
plt.show()


# In[7]:


# TODO: Datasets de treino/validação
# Como o dataset é desbalanceado, o split é estratificado.
# Como o dataset é multi-label, a estratificação é iterativa.

Y = np.stack(df["multi_hot"].values).astype(np.float32)
X = df["image_name"].values

splits = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_index, val_index = next(splits.split(X, Y))

X_train, y_train = X[train_index], Y[train_index]
X_val,   y_val   = X[val_index],   Y[val_index]

check = pd.DataFrame({
    "train": y_train.mean(axis=0),
    "val":   y_val.mean(axis=0)
}, index=mlb.classes_)

print(check.round(4))


# In[8]:


# TODO: visualizar algumas imagens com seus rótulos

EXT = ".jpg"

def show_image_with_label(image, labels):
    images = np.asarray(image)
    labels = np.asarray(labels)
    rows = 2
    num_photos = 8
    colums = 4

    fig, axes = plt.subplots(rows, colums, figsize=(4 * colums, 4 * rows))
    axes = np.array(axes).ravel()

    indexes = np.random.choice(len(images), num_photos, replace=False)
    for ax, i in zip(axes, indexes):
        img = Image.open(os.path.join(IMAGES_DIR, str(images[i]) + EXT))
        label_words = mlb.classes_[labels[i] == 1]

        ax.imshow(img)
        ax.set_title("\n".join(label_words), fontsize=9)
        ax.axis("off")

    for ax in axes[num_photos:]:
        ax.axis("off")
    plt.tight_layout()
    plt.show()

show_image_with_label(X_train, y_train)


# In[9]:


# # TODO: data augmentation (rotate90, horizontal and vertical flips, transposition.)

# def rotate_image(img):
#     return img.rotate(-90)

# def flip_horizontal(img):
#     return img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

# def flip_vertical(img):
#     return img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

# def transpose_image(img):
#     return img.transpose(Image.Transpose.TRANSPOSE)


# def augment_image(image):
#     transformations = [
#         rotate_image,
#         flip_horizontal,
#         flip_vertical,
#         transpose_image
#     ]

#     augmented_images = []

#     for transform in transformations:
#         augmented_images.append(transform(image))

#     return augmented_images

# os.makedirs(AUGMENTED_DIR, exist_ok=True)

# augmented_data = []

# for image_name, label in zip(X_train, y_train.astype(np.int64)):

#     image_path = os.path.join(IMAGES_DIR, image_name + EXT)
#     image = Image.open(image_path).convert("RGB")

#     augmented_data.append({
#         "image_name": image_name,
#         "multi_hot": label
#     })

#     augmented_images = augment_image(image)

#     for i, augmented in enumerate(augmented_images):

#         new_name = f"{image_name}_augmented_{i}"

#         out_path = os.path.join(AUGMENTED_DIR, new_name + EXT)
#         if not os.path.exists(out_path):
#             augmented.save(out_path, quality=95)

#         augmented_data.append({
#             "image_name": new_name,
#             "multi_hot": label
#         })

# augmented_df = pd.DataFrame(augmented_data)

# augmented_df


# In[10]:


# # TODO: Show some augmented images

# def show_augmentation_sequence(image_name, label):

#     original_path = os.path.join(IMAGES_DIR, str(image_name) + EXT)
#     original = Image.open(original_path)

#     augmented_images = []

#     for i in range(4):
#         augmented_name = f"{image_name}_augmented_{i}"
#         augmented_path = os.path.join(
#             AUGMENTED_DIR,
#             augmented_name + EXT
#         )

#         augmented_images.append(Image.open(augmented_path))

#     label_words = mlb.classes_[np.asarray(label) == 1]

#     fig, axes = plt.subplots(1, 5, figsize=(20, 5))

#     titles = [
#         "Original",
#         "Rotate 90°",
#         "Horizontal Flip",
#         "Vertical Flip",
#         "Transpose"
#     ]

#     images = [original] + augmented_images

#     for ax, img, title in zip(axes, images, titles):
#         ax.imshow(img)
#         ax.set_title(title)
#         ax.axis("off")

#     fig.suptitle("Labels: " + ", ".join(label_words))
#     plt.tight_layout()
#     plt.show()

# index = 90

# show_augmentation_sequence(X_train[index], y_train[index])


# In[11]:


#TODO: Adicionando data augmentation online

train_df = pd.DataFrame({
    "path":  [os.path.join(IMAGES_DIR, n + EXT) for n in X_train],
    "label": list(y_train.astype(np.int64)),
})

val_df = pd.DataFrame({
    "path":  [os.path.join(IMAGES_DIR, n + EXT) for n in X_val],
    "label": list(y_val.astype(np.int64)),
})

train_df
val_df


# In[12]:


# #adicionando path na coluna

# rows = []
# for name, label in zip(X_train, y_train.astype(np.int64)):
#     rows.append({"path": os.path.join(IMAGES_DIR, name + EXT), "label": label})
#     for i in range(4):
#         rows.append({
#             "path": os.path.join(AUGMENTED_DIR, f"{name}_augmented_{i}{EXT}"),
#             "label": label,
#         })

# train_df = pd.DataFrame(rows)
# train_df["path"]

# val_df = pd.DataFrame({
#     "path":  [os.path.join(IMAGES_DIR, n + EXT) for n in X_val],
#     "label": list(y_val.astype(np.int64)),
# })

# train_df
# val_df


# ## 3. Modelo

# In[13]:


# TODO: construir o modelo (InceptionV3 como base + cabeça com 17 saídas)

IMG_SIZE = 256
NUM_CLASSES = 17
DROPOUT = 0.4

base_model = keras.applications.InceptionV3(
    weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
base_model.trainable = False

inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = keras.applications.inception_v3.preprocess_input(inputs)
x = base_model(x, training=False)
x = layers.BatchNormalization()(x)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(DROPOUT)(x)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dropout(0.25)(x)
outputs = layers.Dense(NUM_CLASSES, activation="sigmoid", dtype="float32")(x)
model = keras.Model(inputs, outputs, name="inceptionv3_amazon")
model.summary(show_trainable=True)


# ## 4. Treino da cabeça de classificação

# In[14]:


#TODO: criação do dataset
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE

def _ler_com_pil(path):
  img = Image.open(path.decode()).convert("RGB")
  return np.asarray(img , dtype =np.float32)

# adicionando função de data augmentatiion

def augment(image, label):
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.rot90(image, k=tf.random.uniform([], 0, 4, dtype=tf.int32))
    image = tf.cond(
        tf.random.uniform([]) < 0.5,
        lambda: tf.transpose(image, [1, 0, 2]),
        lambda: image,
    )

    escala = tf.random.uniform([], 0.8, 1.0)
    lado = tf.cast(escala * IMG_SIZE, tf.int32)
    image = tf.image.random_crop(image, [lado, lado, 3])
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))

    image = image * tf.random.uniform([], 0.85, 1.15)
    image = tf.image.random_contrast(image, 0.85, 1.15)
    image = tf.clip_by_value(image, 0.0, 255.0)

    return image, label

# def create_dataset(df, training=False):

#     paths = df['path'].values
#     labels = np.stack(df['label'].values).astype('float32')

#     ds = tf.data.Dataset.from_tensor_slices((paths, labels))

#     def load_image(path, label):
#         # image = tf.io.read_file(path)
#         # image = tf.image.decode_jpeg(image, channels=3)
#         # image = tf.image.resize(image, (256, 256))

#         # return image, label

#         image = tf.numpy_function(_ler_com_pil, [path], tf.float32)
#         image.set_shape((256, 256, 3))

#         return image, label

#     ds = ds.map(load_image, num_parallel_calls=AUTOTUNE)

#     if training:
#         ds = ds.shuffle(2048)

#     ds = ds.batch(BATCH_SIZE)
#     ds = ds.prefetch(AUTOTUNE)

#     return ds

def create_dataset(df, training=False):

    paths = df['path'].values
    labels = np.stack(df['label'].values).astype('float32')

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    if training:
        ds = ds.shuffle(len(df), reshuffle_each_iteration=True)

    def load_image(path, label):
        image = tf.numpy_function(_ler_com_pil, [path], tf.float32)
        image.set_shape((256, 256, 3))

        return image, label

    ds = ds.map(load_image, num_parallel_calls=AUTOTUNE)

    if training:
        ds = ds.map(augment, num_parallel_calls=AUTOTUNE)

    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(AUTOTUNE)

    return ds


# In[15]:


train_ds = create_dataset(train_df, training=True)
val_ds = create_dataset(val_df, training=False)


# In[16]:


#TODO: modelo compilado
model.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss='binary_crossentropy',
    metrics=[
        keras.metrics.BinaryAccuracy(name='binary_accuracy')
    ]
)


# In[17]:


# TODO: callbacks
# TODO: práticas contra overfitting

#prática de earlyStopping (a paciência que faz a verificação de quando deve parar)
#(verificar quando colocar as 50 epochs)

early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    min_delta=0,
    patience=10,
    verbose=0,
    mode="auto",
    baseline=None,
    restore_best_weights=False,
    start_from_epoch=0,
)

#ReduceLROnPLATEAU

reduce_lr = keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.1,
    patience=10,
    verbose=0,
    mode="auto",
    min_delta=0.0001,
    cooldown=0,
    min_lr=0.0,
)


# In[18]:


# TODO: treinar a cabeça de classificação (base congelada)

history_head = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    callbacks=[
        early_stopping,
        reduce_lr
    ]
)


# In[19]:


# salvandoo histórico da fase da cabeça (pra auxiliar na fase de avaliação, pra não precisar rodar o treino tudo de novo)
os.makedirs(OUTPUT_DIR, exist_ok=True)
with open(Path(OUTPUT_DIR) / "history_head.json", "w") as f:
    json.dump(history_head.history, f, default=float)
print("Histórico salvo em", Path(OUTPUT_DIR) / "history_head.json")


# In[20]:


# diagnóstico do treino da cabeça

prior = y_train.mean(axis=0)
eps = 1e-7
baseline_bce = -np.mean(y_val * np.log(prior + eps) + (1 - y_val) * np.log(1 - prior + eps))
baseline_acc = np.mean((prior > 0.5).astype(np.float32) == y_val)
print(f"Baseline (prever só o prior) na validação -> BCE: {baseline_bce:.4f} | acurácia binária: {baseline_acc:.4f}")

# 1) Mesmo lote de treino em modo de treino vs. modo de inferência
x_batch, y_batch = next(iter(train_ds))
p_modo_treino = model(x_batch, training=True).numpy()
p_modo_infer = model(x_batch, training=False).numpy()
bce = keras.losses.BinaryCrossentropy()
print(f"\nLote de treino | BCE modo treino: {float(bce(y_batch, p_modo_treino)):.4f} "
      f"| BCE modo inferência: {float(bce(y_batch, p_modo_infer)):.4f}")
print(f"Desvio das predições entre amostras | modo treino: {p_modo_treino.std(axis=0).mean():.4f} "
      f"| modo inferência: {p_modo_infer.std(axis=0).mean():.4f}")

# 2) Loss em modo de inferência sobre um pedaço do TREINO
res_treino = model.evaluate(train_ds.take(100), verbose=0, return_dict=True)
print(f"\nTreino avaliado em modo inferência (100 lotes): {res_treino}")

# 3) Predições na validação: variam entre imagens?
p_val = model.predict(val_ds.take(20), verbose=0)
print(f"Validação | desvio entre amostras: {p_val.std(axis=0).mean():.4f} "
      f"| maior |média - prior|: {np.abs(p_val.mean(axis=0) - prior).max():.4f}")

# 4) Fração de neurônios da Dense(256) sempre zerados (ReLU "morta") no lote
dense_256 = model.layers[-3]
assert isinstance(dense_256, layers.Dense) and dense_256.units == 256, dense_256.name
extrator = keras.Model(model.inputs, dense_256.output)
ativ_modo_treino = extrator(x_batch, training=True).numpy()
ativ_modo_infer = extrator(x_batch, training=False).numpy()
print(f"\nDense(256) | ReLUs mortas | modo treino: {(ativ_modo_treino == 0).all(axis=0).mean():.1%} "
      f"| modo inferência: {(ativ_modo_infer == 0).all(axis=0).mean():.1%}")


# ### Como ler:
# - Treino avaliado em inferência com loss ≈ baseline e desvio ≈ 0 -> o caminho de inferência está quebrado (o modelo só funciona com as estatísticas do lote); NÃO é overfitting. Suspeita principal: a BatchNormalization logo após a base, a única camada além do Dropout que muda entre os modos. Muitas ReLUs mortas só no modo inferência reforçam essa hipótese.
# - Treino em inferência com loss baixo, mas validação ≈ baseline -> overfitting ou diferença entre os conjuntos.

# ## 5. Fine-tuning
# 
# ## Abordagens consideradas
# Referência: discussão do Kaggle *"Struggling to achieve LB 0.93 with fine tune pretrained model"* (Planet: Understanding the Amazon from Space).
# 
# ### Abordagem escolhida: híbrida (estrutura de Fine-tuning simples + LR discriminativa reduzida no platô)
# 1. Fase 1: só o head, com a base fixa. Assim o head deixa de ser aleatória antes de qualquer gradiente chegar à base.
# 2. Fase 2: a base inteira é desfixada e:
#    a. o head recebe 10x a LR da base (LR discriminativa): a base precisa só de ajustes finos, a cabeça precisa se readaptar às features que mudam;
#    b. a LR começa em 1e-4 e é multiplicada por 0.3 sempre que a `val_loss` fica 4 épocas sem melhorar (`ReduceLROnPlateau`). Antes, a LR seguia faixas fixas de épocas; no log de 46 épocas, a `val_loss` foi mínima na época 26 e depois subiu por 20 épocas seguidas com a LR parada em 5e-5 (overfitting);
#    c. usamos Adam a partir de 1e-4;
#    d. as BatchNormalization da base continuam fixas: com lotes de 32, as estatísticas do lote são ruidosas e destruiriam as médias aprendidas no ImageNet;
#    e. weight decay (L2 desacoplada, estilo AdamW) nos pesos, exceto bias e BatchNormalization;
#    f. `EarlyStopping` na `val_loss`, que só pode parar o treino depois de cumpridas as mais de 50 épocas exigidas (cabeça + fine-tuning).
# 3. O melhor modelo (menor `val_loss`) é salvo durante o treino.
# 
# O Keras não tem LR por camada nativamente, então criamos o otimizador `LayerwiseAdam`.

# In[21]:


# Configuração do fine-tuning
# Histórico: faixas fixas de LR [(0, 1e-4), (25, 5e-5), (60, 2e-6)] com 100 épocas.
# No log de 46 épocas, a val_loss foi mínima na época 26 (logo após cair para 5e-5)
# e depois só subiu (overfitting) enquanto a LR ficava parada em 5e-5.
# Agora a LR cai quando a validação estaciona (ReduceLROnPlateau), há weight decay
# e o EarlyStopping só pode parar depois de cumprido o mínimo de épocas do PP3.

HEAD_LR_MULT = 10.0     # a cabeça aprende 10x mais rápido que a base
BASE_LR = 1e-4          # LR inicial da base (cabeça = 1e-3)
WEIGHT_DECAY = 0.02     # L2 desacoplada (estilo AdamW); testar entre 0.01 e 0.05
FT_EPOCHS = 80          # teto; o EarlyStopping costuma parar antes

# ReduceLROnPlateau: multiplica a LR por 0.3 após 4 épocas sem melhora da val_loss
LR_FACTOR = 0.3
LR_PATIENCE = 4
MIN_LR = 1e-7

# PP3: treino superior a 50 épocas no total (cabeça + fine-tuning)
MIN_TOTAL_EPOCHS = 51
ES_PATIENCE = 8
head_epochs = len(history_head.history["loss"])
MIN_FT_EPOCHS = MIN_TOTAL_EPOCHS - head_epochs
# o EarlyStopping só começa a contar aqui, então nunca para antes de MIN_FT_EPOCHS
ES_START_EPOCH = max(0, MIN_FT_EPOCHS - ES_PATIENCE)

WEIGHTS_DIR = Path("pesos")
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
BEST_FT_WEIGHTS = WEIGHTS_DIR / "inceptionv3_ft_best.weights.h5"
FINAL_FT_WEIGHTS = WEIGHTS_DIR / "inceptionv3_ft_final.weights.h5"

print(f"LR inicial: base = {BASE_LR:.0e} | cabeça = {BASE_LR * HEAD_LR_MULT:.0e} | weight decay = {WEIGHT_DECAY}")
print(f"Épocas da cabeça: {head_epochs} | mínimo de épocas no fine-tuning: {MIN_FT_EPOCHS} "
      f"| total mínimo: {head_epochs + MIN_FT_EPOCHS}")


# In[22]:


# Adam com LR discriminativa: cada variável tem um multiplicador sobre a LR base.
class LayerwiseAdam(keras.optimizers.Adam):

    def __init__(self, lr_multipliers, **kwargs):
        super().__init__(**kwargs)
        self._lr_multipliers_by_id = lr_multipliers 
        self._lr_mults = []

    def build(self, var_list):
        if self.built:
            return
        super().build(var_list)
        # mesma ordem de var_list -> mesmo índice que o Adam usa para os seus momentos
        self._lr_mults = [self._lr_multipliers_by_id.get(id(v), 1.0) for v in var_list]

    def update_step(self, gradient, variable, learning_rate):
        mult = self._lr_mults[self._get_variable_index(variable)]
        super().update_step(gradient, variable, learning_rate * mult)


# In[23]:


# Descongela a base inteira, mantendo as BatchNormalization fixadas
base_model.trainable = True
for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

# Multiplicadores de LR
lr_multipliers = {}
for layer in model.layers:
    if layer is base_model:
        continue
    for v in layer.trainable_weights:
        lr_multipliers[id(v)] = HEAD_LR_MULT

n_base = sum(int(np.prod(v.shape)) for v in base_model.trainable_weights)
n_cabeca = sum(int(np.prod(v.shape)) for v in model.trainable_weights) - n_base
print(f"Parâmetros treináveis | base: {n_base:,} | cabeça: {n_cabeca:,}")

ft_optimizer = LayerwiseAdam(
    lr_multipliers=lr_multipliers,
    learning_rate=BASE_LR,
    weight_decay=WEIGHT_DECAY,
)
# Sem weight decay em bias e na BatchNormalization da cabeça (precisa vir antes do build)
ft_optimizer.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
ft_optimizer.build(model.trainable_variables)
mults = np.array(ft_optimizer._lr_mults)
print(f"Variáveis com LR da base (x1): {(mults == 1.0).sum()} | "
      f"com LR da cabeça (x{HEAD_LR_MULT:g}): {(mults == HEAD_LR_MULT).sum()}")

# Compila novamente com o otimizador de LR discriminativa
model.compile(
    optimizer=ft_optimizer,
    loss="binary_crossentropy",
    metrics=[
        keras.metrics.BinaryAccuracy(name="binary_accuracy"),
        keras.metrics.FBetaScore(beta=2.0, average="micro", threshold=0.2, name="f2"),
    ],
)


# In[ ]:


# Callbacks e treino do fine-tuning
ft_callbacks = [
    # reduz a LR (base e cabeça, mantendo a razão de 10x) quando a val_loss estaciona
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=LR_FACTOR,
        patience=LR_PATIENCE,
        min_lr=MIN_LR,
        verbose=1,
    ),
    # para o treino quando a val_loss para de melhorar, mas só depois do mínimo de épocas.
    # restore_best_weights=False: com start_from_epoch ele só enxergaria as épocas
    # posteriores; o melhor modelo global vem do ModelCheckpoint logo abaixo.
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=ES_PATIENCE,
        start_from_epoch=ES_START_EPOCH,
        restore_best_weights=False,
        verbose=1,
    ),
    # guarda o modelo de menor val_loss
    keras.callbacks.ModelCheckpoint(
        filepath=str(BEST_FT_WEIGHTS),
        monitor="val_loss",
        mode="min",
        save_best_only=True,
        save_weights_only=True,
        verbose=1,
    ),
]

history_ft = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=FT_EPOCHS,
    callbacks=ft_callbacks,
)

total_epocas = head_epochs + len(history_ft.history["loss"])
print(f"Épocas no total (cabeça + fine-tuning): {total_epocas}")
assert total_epocas > 50, "O PP3 exige mais de 50 épocas de treino"

# Restaura o melhor modelo (menor val_loss) e salva os pesos finais
model.load_weights(str(BEST_FT_WEIGHTS))
model.save_weights(str(FINAL_FT_WEIGHTS))
print("Pesos finais salvos em", FINAL_FT_WEIGHTS)


# In[ ]:


# salvando o histórico do fine tuning (também pra auxiliar na fase de avaliação)
os.makedirs(OUTPUT_DIR, exist_ok=True)
with open(Path(OUTPUT_DIR) / "history_ft.json", "w") as f:
    json.dump(history_ft.history, f, default=float)
print("Histórico salvo em", Path(OUTPUT_DIR) / "history_ft.json")


# In[ ]:


# Curvas do fine-tuning: loss, F2 e taxa de aprendizado (linhas tracejadas = redução da LR)
h = history_ft.history
epocas = np.arange(1, len(h["loss"]) + 1)
lr_base = np.asarray(h["learning_rate"], dtype=float)  # LR registrada pelo Keras a cada época
trocas = [e + 0.5 for e in range(1, len(lr_base)) if lr_base[e] < lr_base[e - 1]]

fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
for ax, (metrica, titulo) in zip(axes[:2], [("loss", "Loss (BCE)"), ("f2", "F2 (micro, limiar 0.2)")]):
    ax.plot(epocas, h[metrica], label="treino")
    ax.plot(epocas, h[f"val_{metrica}"], label="validação")
    ax.set_title(titulo)
    ax.set_xlabel("época do fine-tuning")
    ax.legend()

axes[2].plot(epocas, lr_base, label="base")
axes[2].plot(epocas, lr_base * HEAD_LR_MULT, label="cabeça")
axes[2].set_yscale("log")
axes[2].set_title("Taxa de aprendizado")
axes[2].set_xlabel("época do fine-tuning")
axes[2].legend()

for ax in axes:
    for x in trocas:
        ax.axvline(x, color="gray", linestyle="--", linewidth=0.8)

plt.tight_layout()
plt.show()

melhor = int(np.argmin(h["val_loss"]))
print(f"Melhor época: {melhor + 1} | val_loss: {h['val_loss'][melhor]:.4f} | val_f2: {h['val_f2'][melhor]:.4f}")


# ## 6. Avaliação

# In[ ]:


# TODO: avaliar o modelo (curvas por época, F-score, matriz de confusão por rótulo)


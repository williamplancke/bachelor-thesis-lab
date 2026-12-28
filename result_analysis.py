import pandas as pd
import matplotlib.pyplot as plt
import math
df_results = pd.read_csv("./results.csv")
df_results_only_params = df_results.drop(columns=["accuracy", "macro_f1"])
mean_accuracy = df_results["accuracy"].mean()
sqrt_features = len(df_results_only_params.columns) ** 0.5
sqrt_features = math.ceil(sqrt_features)
fig, axs = plt.subplots(sqrt_features, sqrt_features, figsize=(25,15))
i = 0
j = 0
for col in df_results_only_params.columns:
    axs[i,j].scatter(df_results[col], df_results["accuracy"])
    axs[i,j].set_title(col)
    if i >= sqrt_features - 1:
        i = -1
        j += 1
    i += 1
fig.savefig("./plot")
print(f"Mean accuracy for word tok: {df_results.loc[df_results["tokenizer_instance"] == "word", "accuracy"].mean()}")
print(f"Mean accuracy for subword-bpe tok: {df_results.loc[df_results["tokenizer_instance"] == "subword-bpe", "accuracy"].mean()}")
print(f"Mean accuracy for intent-classifier: {df_results.loc[df_results["architecture"] == "mean-pooling", "accuracy"].mean()}")
print(f"Mean accuracy for transformer-classifier: {df_results.loc[df_results["architecture"] == "transformer-encoder", "accuracy"].mean()}")
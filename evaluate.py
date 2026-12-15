import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from torchvision import transforms

from datasets import PlantCSV
from models import build_model, count_params
from utils import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE, get_device



def eval_transform(img_size): # Evaluation transform (same as val/test in datasets.py: resize, no augmentation)
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


@torch.no_grad() #wrap the function so it doesnt calculate gradients. This saves memory and speeds up inference.
def predict(model, loader, device):
    model.eval()  # eval mode: dropout OFF. Same as lab
    labels, preds, confs = [], [], [] #Labels = true labels, preds = predicted labels, confs = how sure the model was about its prediction.
    start = time.time() #measuring speed. 
    for images, y in loader: #loop over test
        logits = model(images.to(device)) #move to gpu if available and run the model to get the raw scores (logits) for each class.
        probs = torch.softmax(logits.float(), dim=1)  # softmax only to SHOW confidence
        conf, pred = probs.max(dim=1)
        labels.append(y) 
        preds.append(pred.cpu())
        confs.append(conf.cpu()) #save results to use later.
    if device.type == "cuda":
        torch.cuda.synchronize()  # wait for the GPU to finish so the timing is accurate
    secs = time.time() - start
    return (torch.cat(labels).numpy(), torch.cat(preds).numpy(), torch.cat(confs).numpy(), secs) # return all the results as numpy arrays and the total time taken to run the predictions.


def short(name):
    """'Tomato___Early_blight' -> 'Tomato: Early blight' (readable plot labels)."""
    plant, _, disease = name.partition("___")
    return f"{plant.replace('_', ' ')}: {disease.replace('_', ' ')}"


def plot_confusion(cm, classes, title, out_path): 
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1) #cm = confusion matrix. row = true class, column = predicted class. 
    fig, ax = plt.subplots(figsize=(14, 12)) #chart to fit all labels
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1) #imshow draws the grid as a heatmap: 0 = white, 1 = dark blue
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels([short(c) for c in classes], rotation=90, fontsize=7)
    ax.set_yticklabels([short(c) for c in classes], fontsize=7) # ^ Puts one tick per class on both axes and labels them with the readable names. The x-labels are rotated 90° so they fit.
    ax.set(xlabel="predicted class", ylabel="true class", title=title) #Axis titles, plus a color scale bar on the side so readers know dark = high fraction
    fig.colorbar(im, ax=ax, fraction=0.046, label="fraction of true class")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig) # ^ Trim whitespace, save the PNG, and plt.close frees memory


def plot_errors(rows, data_dir, labels, preds, confs, classes, out_path, k=12): # Makes a grid of the 12 most confident wrong predictions.
    wrong = np.where(labels != preds)[0] #where are the wrong ones.
    if len(wrong) == 0:
        return #stop if its perfect
    wrong = wrong[np.argsort(-confs[wrong])][:k] #sort mistakes by confidence, keep top 12
    cols = 4
    rows_n = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 3.2, rows_n * 3.6))
    for ax in np.atleast_1d(axes).ravel(): # Hide axes and ticks on every cell, since these are photos, .ravel() flattens the 3×4 grid into a simple list of 12 cells to loop over
        ax.axis("off")
    for ax, i in zip(np.atleast_1d(axes).ravel(), wrong): #zip pairs each cell with one mistake
        ax.imshow(Image.open(Path(data_dir) / rows[i]["path"]).convert("RGB"))
        ax.set_title(f"true: {short(classes[labels[i]])}\npred: {short(classes[preds[i]])}" f"\nconf {confs[i]:.2f}", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig) #Save and close, same as before

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn"], default="cnn") # which model to evaluate (only the CNN)
    ap.add_argument("--data-dir", required=True) # where the color images are.
    ap.add_argument("--splits-dir", default="splits") # where the data splits are stored
    ap.add_argument("--batch-size", type=int, default=128) # how many images to process at once. Larger = faster, but uses more GPU memory.
    ap.add_argument("--workers", type=int, default=4) # how many subprocesses to use for data loading
    args = ap.parse_args() #read what you typed so you can use it in the code below.

    device = get_device() #pick GOU if available, otherwise CPU
    ckpt = torch.load(Path("checkpoints") / f"{args.model}_best.pt", map_location=device)
    classes = ckpt["classes"] # 38 class names. 
    model = build_model(args.model, len(classes)) #create a fresh model with the right number of output classes (38)
    model.load_state_dict(ckpt["state_dict"]) #fills it with saved best weights
    model.to(device) #moves it to GPU
    print(f"Loaded {args.model} from epoch {ckpt['epoch']} (val acc {ckpt['val_acc']:.4f})") #had issues with running it on CPU so this ensured i was in the right place.

   #test sets
    test_ds = PlantCSV(Path(args.splits_dir) / "test.csv", args.data_dir,
                       eval_transform(IMG_SIZE[args.model]))
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers)
    labels, preds, confs, secs = predict(model, test_loader, device)
    n = len(labels)
    acc = float((labels == preds).mean())
    macro_f1 = float(f1_score(labels, preds, average="macro"))
    weighted_f1 = float(f1_score(labels, preds, average="weighted"))
    print(f"TEST  accuracy {acc:.4f} | macro-F1 {macro_f1:.4f} | weighted-F1 {weighted_f1:.4f}")

    out = Path("results")
    out.mkdir(exist_ok=True) 

    # Per-class precision / recall / F1
    report = classification_report(labels, preds, labels=range(len(classes)), target_names=classes, output_dict=True, zero_division=0) # output_dict=True returns a dictionary instead of printed text, so we can save it
    #zero_division=0: if a class is never predicted, report 0 instead of crashing
    with open(out / f"{args.model}_per_class.csv", "w", newline="") as f: #accuracy = recall. precision = how many of the predicted class were correct.
        # f1 = harmonic mean of precision and recall. support = how many images of that class were in the test set.
        w = csv.writer(f)
        # Per-class accuracy (as in the Fashion-MNIST lab)
        w.writerow(["class", "accuracy (recall)", "precision", "f1", "support"])
        for c in classes:
            r = report[c]
            w.writerow([c, f"{r['recall']:.4f}", f"{r['precision']:.4f}", f"{r['f1-score']:.4f}", int(r["support"])])

    # Confusion matrix + the most common mistakes
    cm = confusion_matrix(labels, preds, labels=range(len(classes)))
    plot_confusion(cm, classes, f"{args.model} - test confusion matrix (row-normalized)", out / f"{args.model}_confusion.png") #Builds the 38×38 count grid and draws it with plot_confusion
    pairs = Counter((classes[t], classes[p]) for t, p in zip(labels, preds) if t != p) # For every wrong prediction, makes a (true class, predicted class) pair, and Counter tallies how often each pair happens
    with open(out / f"{args.model}_top_confusions.csv", "w", newline="") as f: # Saves the 15 most common mistakes. This is the heart of your error analysis: "the model most often confused X with Y because
        w = csv.writer(f)
        w.writerow(["true", "predicted", "count"])
        for (t, p), c in pairs.most_common(15):
            w.writerow([t, p, c])

    plot_errors(test_loader.dataset.rows, args.data_dir, labels, preds, confs, classes, out / f"{args.model}_errors.png") # Draws the 12 most confident mistakes as pictures

    metrics = { # save the summary metrics to a JSON file for the report.
        "model": args.model,
        "parameters": count_params(model),
        "best_epoch": ckpt["epoch"],
        "val_accuracy": ckpt["val_acc"],
        "val_macro_f1": ckpt["val_f1"],
        "test_images": n,
        "test_accuracy": acc,
        "test_macro_f1": macro_f1,
        "test_weighted_f1": weighted_f1,
        "test_errors": int((labels != preds).sum()),
        "ms_per_image": round(secs / n * 1000, 3),
    }

    (out / f"{args.model}_metrics.json").write_text(json.dumps(metrics, indent=2)) #indent=2 makes the file readable if you open it, saved as results/<model>_metrics.json
    print(f"Wrote results to {out}/")


if __name__ == "__main__":
    main()

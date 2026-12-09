# AI-Lab-Tasks

Artificial Intelligence Lab (BSE-5B), Bahria University Karachi, Fall 2026.
Python solutions for every lab task, the Open Ended Lab (OEL), and the lab manuals / reports.

## Repository structure

| Folder | Contents |
|---|---|
| `lab01` ... `lab12` | One file per task: `task01.py`, `task02.py`, ... (plus the datasets that a lab needs) |
| `oel` | Open Ended Lab: Amazon product reviews classification (Colab notebooks, dataset, paper, report) |
| `docs` | Lab reports and manuals (Word files) |
| `pdfs` | PDF versions of the lab reports and the mid-term paper |

## Labs

| Lab | Topic | Tasks |
|---|---|---|
| 01 | Introduction to AI and Google Colab | 6 |
| 02 | Python data structures (lists, sets, tuples, dictionaries) | 6 |
| 03 | Search algorithms (BFS, DFS, heuristic search, f(n) = g(n) + h(n), hill climbing) | 5 |
| 04 | Data analysis with pandas (Apple Store and student scores datasets) | 2 |
| 05 | Decision Tree, Random Forest and Logistic Regression (heart attack and telecom churn datasets) | 3 files (`task03_04.py` covers tasks 3 and 4) |
| 06 | Convolutional Neural Networks (plant disease images, Fashion-MNIST) | 2 |
| 07 | Transfer learning and fine-tuning (ResNet-50, MobileNetV2, InceptionV3) | 3 |
| 08 | GANs in PyTorch (GAN, conditional GAN, tabular data GAN) | 3 |
| 09 | Computer vision filters (noise removal, sharpening, edge filters, ResNet-50 feature maps) | 3 |
| 10 | Edge detection, YOLOv5 and ResNet feature maps | 3 |
| 11 | Object detection with YOLOv5 (images and video) | 2 |
| 12 | Natural Language Processing (tokenization, Bag of Words, sentiment analysis, question answering, translation, summarization, chatbot) | 5 |

## OEL: Amazon Product Reviews Classification

Classifies Amazon Alexa reviews as Positive or Negative using only classical text preprocessing (NLTK) and Bag of Words features. No pre-trained models are used.

- `OEL_Amazon_Reviews_Classification.ipynb`: supervised approach. Decision Tree, Random Forest, Logistic Regression and a Keras Dense network, compared with Precision, Recall and F1 of the Negative class.
- `OEL_Amazon_Reviews_Unsupervised_KMeans.ipynb`: unsupervised approach. K-Means, Agglomerative Clustering and Gaussian Mixture are trained without labels, and the `feedback` column is used only at the end to validate the clusters.
- `amazon_alexa.tsv`: the dataset.

The notebooks download the dataset automatically in Colab (`!gdown ...`).

## How to run

- Labs 01-05 run with plain Python 3 and `pandas` / `scikit-learn`. Run a lab from inside its folder so that the CSV files are found.
- Labs 06-12 and the OEL notebooks need TensorFlow, PyTorch, OpenCV, NLTK and similar libraries, so they are meant to run on [Google Colab](https://colab.research.google.com/) (some use a GPU).
- Tasks that read images or videos (labs 09-11) expect your own files, for example `/content/animal.jfif`. Change the paths to your files.

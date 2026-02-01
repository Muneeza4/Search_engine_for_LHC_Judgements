# Search_engine_for_LHC_Judgements

# Judicial Search Engine (Gradio App)

This project implements a **Judicial Search Engine** that allows users to search legal judgments using:
- Boolean Search
- Exact Phrase Search
- Wildcard Search  

The system uses **TF-IDF vectorization** and **cosine similarity** for document ranking and is deployed using **Gradio on Hugging Face Spaces**.

---

## Features
- Boolean queries (`and`, `or`, `not`)
- Exact phrase matching
- Wildcard search (`*`)
- TF-IDF based document ranking
- Snippet generation for quick context
- Web-based interface using Gradio
- Free cloud deployment (no credit card required)

---

## Technologies Used
- Python
- Gradio
- Pandas
- NLTK
- Scikit-learn
- Hugging Face Spaces

---

## Project Structure

judicial-search-engine/
│
├── app.py # Main Gradio application
├── judgements_dataset.csv # Dataset of judicial documents
├── requirements.txt # Python dependencies
├── README.md # Project documentation


---

##  Dataset
The dataset (`judgements_dataset.csv`) has scrapped from LHC website , you can scrape more than this using python code file of scrapping: Final csv after has
- `doc_id`   : Unique document ID (starting from 1)
- `file_name`: Name of the judgment file
- `content` : Full text of the judgment

---

##  Installation (Local Setup)

```bash
pip install -r requirements.txt
python app.py

## 🚀 Deployment on Hugging Face (Gradio)

Follow these steps to deploy the Judicial Search Engine on Hugging Face Spaces using **Gradio**.

### Step 1: Create a Hugging Face Account
- Go to https://huggingface.co
- Sign up using email or GitHub  

---

### Step 2: Create a New Space
1. Login to Hugging Face
2. Click **Profile → New Space**
3. Fill in the details:
   - **Space Name**: `judicial-search-engine`
   - **SDK**: `Gradio`
   - **Visibility**: `Public`
4. Click **Create Space**

---

### Step 3: Upload Project Files
Upload the following files to the Space repository:

- `app.py`
- `judgements_dataset.csv`
- `requirements.txt`
- `README.md`

Make sure the file names match exactly.

---

### Step 4: Automatic Build & Run
- Hugging Face will automatically install dependencies from `requirements.txt`
- The Gradio application will start using `app.py`
- Wait until the Space status shows **Running (green)**

---

### Step 5: Access the Application
- Open the Space page
- The app will load directly inside the page
- You can also open it in a new browser tab using the public URL:

Here os my link : https://muneeza3-search-engine-lhc-judgements.hf.space/?logs=container&__theme=system&deep_link=Tlhn1RRC840

#🎫 Ticket Classifier

Welcome to Ticket Classifier! 🎫  
This is my very first machine learning project, built as part of my learning journey into data science and NLP. It automatically classifies support tickets based on their content, helping teams respond faster and more efficiently. Whether it's IT issues, customer queries, or internal requests, this tool streamlines resolution and improves service quality.


##✨ Features
- 🔍 Automatic Ticket Classification – Uses NLP and ML to categorize support tickets based on their text.
- ⚡ Fast Inference – Loads a pre-trained model (pipeline.pkl) for quick predictions.
- 📊 Evaluation Metrics – Includes precision, recall, F1-score, and confusion matrix for model assessment.
- 📁 Modular Structure – Clean project layout with separate folders for data, documentation, and code.
- 📄 Detailed Documentation – Markdown-based docs for easy understanding and future improvements.


##📁 Project Structure

```plaintext
Ticket_Classifier/
├── data/                     # Contains dataset and dataset README
│   ├── full_tickets.csv      # Full ticket dataset used for training/testing
│   └── README.md             # Description of the dataset
├── docs/                     # Project documentation in Markdown format
│   └── documentation.md      # Technical and design documentation
├── app.py                    # Main Flask application script
├── requirements.txt          # Python dependencies for running the app
├── pipeline.pkl              # Trained ML pipeline (model + preprocessing)
├── LICENSE                   # Project license (e.g., MIT, Apache 2.0)
└── README.md                 # Project overview and usage instructions
```

##📄 Documentation

Full project documentation is available in [`docs/documentation.md`](docs/documentation.md), covering:

- Introduction and problem statement
- Dataset overview
- Preprocessing steps
- Modeling approach and improvements
- Evaluation metrics
- Visualizations
- Conclusion and next steps

## 🚀 Getting Started

```bash
pip install -r requirements.txt
python aap.py


##📦 Model

The model was trained using scikit-learn on a dataset of support tickets. The pipeline includes preprocessing, vectorization, and classification.The trained model is saved as pipeline.pkl and can be loaded for inference.

## 📝 License

This project is licensed under the [MIT License](LICENSE).  
You are free to use, modify, and distribute this software with proper attribution.

## 🤝 Contributing

Contributions are welcome! If you’d like to improve the model, add new features, or fix bugs, feel free to fork the repo and submit a pull request. For major changes, please open an issue first to discuss what you'd like to do.

Let’s build something awesome together!

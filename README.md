# ChatExtractorDemo

A Streamlit app for extracting, summarizing, and organizing group chat messages into actionable project tasks and readable summaries.

## Features
- **Teams-like Chat UI**: Modern, alternating message bubbles, avatars, and stylish app bar.
- **Message Clustering**: Uses SBERT embeddings and KMeans/DBSCAN to group related messages.
- **Task Extraction**: Detects actionable items, assignees, due dates, and priorities from chat.
- **Project Structure Generation**: Builds a readable, multi-phase project plan from chat context.
- **Rich Summaries**: Generates multi-line, third-person summaries of group discussions.
- **Interactive UI**: Message input, task editing, and feedback with clear buttons and visual cues.

## How It Works
1. **Input Messages**: Paste or type group chat messages in the sidebar.
2. **Analyze**: The app clusters messages, extracts tasks, and builds a project structure.
3. **View Output**: See a readable summary, detailed project plan, and actionable tasks.

## Technologies Used
- Python 3.8+
- [Streamlit](https://streamlit.io/) (UI framework)
- [SentenceTransformer (SBERT)](https://www.sbert.net/) (embeddings)
- [scikit-learn](https://scikit-learn.org/) (clustering)
- Git (for version control)

## Setup Instructions
1. **Clone the repository**:
   ```powershell
   git clone https://github.com/yourusername/ChatExtractorDemo.git
   cd ChatExtractorDemo
   ```
2. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```
3. **Run the app**:
   ```powershell
   streamlit run app.py
   ```

## Usage
- Enter chat messages in the sidebar and click "Analyze".
- View the project structure, summary, and tasks in the main area.
- Edit tasks and interact with the UI for feedback.

## Customization
- Refactor the UI in `app.py` to change layout, colors, or add new features.
- Update clustering or summary logic for different chat formats.

## Troubleshooting
- If you see a white screen, ensure all dependencies are installed and Streamlit is up to date.
- For Git issues, verify Git is installed and added to your system PATH.

## License
MIT License

## Author
Your Name

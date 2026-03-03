import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score
)
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import re
import warnings

warnings.filterwarnings('ignore')


# ============================================
# FIX 1: NLTK Download with proper error handling
# ============================================
@st.cache_resource
def download_nltk_resources():
    """Download required NLTK resources with proper error handling"""
    resources = [
        ('tokenizers/punkt_tab', 'punkt_tab'),
        ('tokenizers/punkt', 'punkt'),
        ('corpora/stopwords', 'stopwords')
    ]
    
    for resource_path, resource_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            try:
                nltk.download(resource_name, quiet=True)
            except Exception:
                pass

download_nltk_resources()


# ============================================
# FIX 2: Define preprocess_text at module level (outside try blocks)
# ============================================
def preprocess_text(text):
    """Preprocess text by lowercasing, removing special characters, and stopwords"""
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    
    # Handle tokenization with fallback
    try:
        tokens = word_tokenize(text)
    except Exception:
        tokens = text.split()
    
    # Handle stopwords with fallback
    try:
        stop_words = set(stopwords.words('english'))
    except Exception:
        stop_words = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 
                      'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
                      'would', 'could', 'should', 'may', 'might', 'must', 'shall',
                      'can', 'need', 'dare', 'ought', 'used', 'to', 'of', 'in',
                      'for', 'on', 'with', 'at', 'by', 'from', 'as', 'into',
                      'through', 'during', 'before', 'after', 'above', 'below',
                      'between', 'under', 'again', 'further', 'then', 'once',
                      'and', 'but', 'or', 'nor', 'so', 'yet', 'both', 'either',
                      'neither', 'not', 'only', 'own', 'same', 'than', 'too',
                      'very', 'just', 'also', 'now', 'here', 'there', 'when',
                      'where', 'why', 'how', 'all', 'each', 'every', 'both',
                      'few', 'more', 'most', 'other', 'some', 'such', 'no',
                      'any', 'this', 'that', 'these', 'those', 'i', 'me', 'my',
                      'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your',
                      'yours', 'yourself', 'yourselves', 'he', 'him', 'his',
                      'himself', 'she', 'her', 'hers', 'herself', 'it', 'its',
                      'itself', 'they', 'them', 'their', 'theirs', 'themselves',
                      'what', 'which', 'who', 'whom'}
    
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
    return ' '.join(tokens)


# ============================================
# Streamlit Page Configuration
# ============================================
st.set_page_config(page_title="Ticket Classification", page_icon="🎫", layout="wide")
st.title("🎫 Multi-Language Support Ticket Classification")
st.markdown("### Intelligent Ticket Categorization & Topic Analysis")


# ============================================
# FIX 4: Initialize session state for storing models (solves scope issues)
# ============================================
if 'clf' not in st.session_state:
    st.session_state.clf = None
if 'tfidf' not in st.session_state:
    st.session_state.tfidf = None
if 'lda' not in st.session_state:
    st.session_state.lda = None
if 'count_vec' not in st.session_state:
    st.session_state.count_vec = None
if 'tfidf_matrix' not in st.session_state:
    st.session_state.tfidf_matrix = None


st.sidebar.header("⚙️ Configuration")
uploaded_file = st.sidebar.file_uploader("📁 Upload Ticket Dataset (CSV)", type="csv")

if uploaded_file is not None:
    
    try:
        df = pd.read_csv(uploaded_file)
        st.sidebar.success("✅ Data loaded!")
    except Exception as e:
        st.error(f"❌ Error loading file: {str(e)}")
        st.stop()
    
    with st.expander("📋 Dataset Overview", expanded=False):
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Records", f"{len(df):,}")
        col2.metric("Total Columns", len(df.columns))
        col3.metric("Memory Usage", f"{df.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB")
        st.dataframe(df.head(10), use_container_width=True)
        st.write(f"**Columns:** {df.columns.tolist()}")
    
    st.sidebar.subheader("📊 Column Selection")
    
    cols = df.columns.tolist()
    if len(cols) < 1:
        st.error("Dataset must have at least 1 column")
        st.stop()
    
    text_col = st.sidebar.selectbox(
        "📝 Select Text Column",
        cols,
        help="Column containing ticket text/description"
    )
    
    # Check if there's a label column
    label_col = None
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    if len(categorical_cols) > 1:
        label_options = [None] + [col for col in categorical_cols if col != text_col]
        label_col = st.sidebar.selectbox(
            "🏷️ Select Label Column (Optional)",
            label_options,
            help="Column with ticket categories/labels"
        )
    
    try:
        # Data cleaning
        df[text_col] = df[text_col].fillna("").astype(str)
        
        # Remove empty texts
        df = df[df[text_col].str.strip() != ""].reset_index(drop=True)
        
        if len(df) < 2:
            st.error("❌ Not enough valid text data")
            st.stop()
        
        st.sidebar.success(f"✅ Processed: {len(df):,} tickets")
        
    except Exception as e:
        st.error(f"❌ Error processing data: {str(e)}")
        st.stop()
    
    # ============================================
    # Data Analysis Section
    # ============================================
    st.header("📊 Data Analysis")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.subheader("📈 Text Length Distribution")
        text_lengths = df[text_col].str.len()
        word_counts = df[text_col].str.split().str.len()
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 4))
        
        axes[0].hist(text_lengths, bins=50, color='#1f77b4', edgecolor='black', alpha=0.7)
        axes[0].set_xlabel("Character Count")
        axes[0].set_ylabel("Frequency")
        axes[0].set_title("Text Length Distribution")
        axes[0].grid(True, alpha=0.3)
        
        axes[1].hist(word_counts, bins=50, color='#ff7f0e', edgecolor='black', alpha=0.7)
        axes[1].set_xlabel("Word Count")
        axes[1].set_ylabel("Frequency")
        axes[1].set_title("Word Count Distribution")
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)  # FIX 6: Close figure to prevent memory leak
    
    with col1:
        st.subheader("📊 Text Statistics")
        col1a, col1b, col1c = st.columns(3)
        col1a.metric("Avg Length", f"{text_lengths.mean():.0f} chars")
        col1b.metric("Avg Words", f"{word_counts.mean():.0f} words")
        col1c.metric("Max Length", f"{text_lengths.max():,} chars")
    
    # Label analysis
    if label_col:
        st.subheader("🏷️ Label Distribution")
        
        col1, col2 = st.columns(2)
        
        with col1:
            label_counts = df[label_col].value_counts()
            
            fig, ax = plt.subplots(figsize=(10, 6))
            label_counts.plot(kind='barh', ax=ax, color='#2ca02c', edgecolor='black')
            ax.set_xlabel("Count")
            ax.set_title(f"{label_col} Distribution")
            ax.grid(True, alpha=0.3, axis='x')
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)  # FIX 6
        
        with col2:
            fig, ax = plt.subplots(figsize=(10, 6))
            label_counts.plot(kind='pie', ax=ax, autopct='%1.1f%%')
            ax.set_ylabel("")
            ax.set_title(f"{label_col} Proportion")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)  # FIX 6
    
    # ============================================
    # Text Processing & Topic Modeling Section
    # ============================================
    st.header("🔍 Text Processing & Topic Modeling")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        min_df = st.slider("Minimum Document Frequency", 1, 20, 5)
    with col2:
        max_df = st.slider("Maximum Document Frequency (%)", 50, 100, 95)
    with col3:
        n_topics = st.slider("Number of Topics (LDA)", 2, 20, 5)
    
    st.write("⏳ Processing texts...")
    
    try:
        with st.spinner("🔄 Preprocessing texts..."):
            df['processed_text'] = df[text_col].apply(preprocess_text)
        
        # Filter out empty processed texts
        df = df[df['processed_text'].str.strip() != ""].reset_index(drop=True)
        
        if len(df) < 2:
            st.error("❌ Not enough valid processed text data")
            st.stop()
        
        st.success("✅ Text preprocessing complete!")
        
        # TF-IDF Vectorization
        with st.spinner("📊 Creating TF-IDF vectors..."):
            tfidf = TfidfVectorizer(
                min_df=min_df,
                max_df=max_df/100,
                max_features=5000,
                ngram_range=(1, 2)
            )
            tfidf_matrix = tfidf.fit_transform(df['processed_text'])
            
            # FIX 4: Store in session state
            st.session_state.tfidf = tfidf
            st.session_state.tfidf_matrix = tfidf_matrix
        
        st.success(f"✅ TF-IDF matrix created: {tfidf_matrix.shape}")
        
        # Top Terms
        st.subheader("🔤 Top TF-IDF Terms")
        
        feature_names = tfidf.get_feature_names_out()
        
        # FIX 7: Use proper array conversion
        tfidf_scores = np.asarray(tfidf_matrix.sum(axis=0)).flatten()
        top_indices = tfidf_scores.argsort()[-20:][::-1]
        top_terms = [feature_names[i] for i in top_indices]
        top_scores = tfidf_scores[top_indices]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        y_pos = range(len(top_terms))
        ax.barh(y_pos, top_scores, color='#d62728', edgecolor='black')
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top_terms)
        ax.set_xlabel("TF-IDF Score")
        ax.set_title("Top 20 Most Important Terms")
        ax.grid(True, alpha=0.3, axis='x')
        ax.invert_yaxis()
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)  # FIX 6
        
        # LDA Topic Modeling
        st.subheader("📚 Topic Modeling (LDA)")
        
        with st.spinner(f"🔄 Training LDA with {n_topics} topics..."):
            count_vec = CountVectorizer(
                min_df=min_df,
                max_df=max_df/100,
                max_features=5000,
                stop_words='english'
            )
            count_matrix = count_vec.fit_transform(df['processed_text'])
            
            # FIX 4: Store in session state
            st.session_state.count_vec = count_vec
            
            lda = LatentDirichletAllocation(
                n_components=n_topics,
                random_state=42,
                max_iter=20
            )
            lda.fit(count_matrix)
            
            # FIX 4: Store in session state
            st.session_state.lda = lda
        
        st.success("✅ LDA model trained!")
        
        # Display topics
        st.markdown("**Topics Discovered:**")
        
        vocab = count_vec.get_feature_names_out()
        for topic_idx, topic in enumerate(lda.components_):
            top_word_indices = topic.argsort()[-10:][::-1]
            top_words = [vocab[i] for i in top_word_indices]
            st.write(f"**Topic {topic_idx + 1}:** {', '.join(top_words)}")
        
    except Exception as e:
        st.error(f"❌ Error in text processing: {str(e)}")
        import traceback
        st.error(f"Details: {traceback.format_exc()}")
        st.stop()
    
    # ============================================
    # Classification Section
    # ============================================
    if label_col:
        st.header("🤖 Text Classification")
        
        col1, col2 = st.columns(2)
        
        with col1:
            test_size = st.slider("Test Set Size", 0.1, 0.4, 0.2)
        with col2:
            classifier_type = st.selectbox(
                "Select Classifier",
                ["Naive Bayes", "SVM", "Random Forest"]
            )
        
        st.write("⏳ Training classifier...")
        
        try:
            # FIX 9: Check minimum samples per class for stratified split
            min_samples_per_class = df[label_col].value_counts().min()
            use_stratify = min_samples_per_class >= 2
            
            if not use_stratify:
                st.warning("⚠️ Some classes have very few samples. Stratified split disabled.")
            
            X_train, X_test, y_train, y_test = train_test_split(
                tfidf_matrix,
                df[label_col],
                test_size=test_size,
                random_state=42,
                stratify=df[label_col] if use_stratify else None
            )
            
            with st.spinner(f"🔄 Training {classifier_type}..."):
                if classifier_type == "Naive Bayes":
                    clf = MultinomialNB()
                elif classifier_type == "SVM":
                    clf = LinearSVC(max_iter=2000, random_state=42)
                else:
                    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
                
                clf.fit(X_train, y_train)
                y_pred = clf.predict(X_test)
                
                # FIX 4: Store in session state
                st.session_state.clf = clf
            
            st.success(f"✅ {classifier_type} trained!")
            
            # Metrics
            st.subheader("📊 Model Performance")
            
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
            recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
            
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Accuracy", f"{accuracy:.4f}")
            col2.metric("Precision", f"{precision:.4f}")
            col3.metric("Recall", f"{recall:.4f}")
            col4.metric("F1 Score", f"{f1:.4f}")
            
            # FIX 8: Confusion Matrix with proper labels
            st.subheader("🔀 Confusion Matrix")
            
            cm = confusion_matrix(y_test, y_pred)
            labels = sorted(y_test.unique())
            
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(
                cm, 
                annot=True, 
                fmt='d', 
                cmap='Blues', 
                cbar=True, 
                ax=ax,
                xticklabels=labels,
                yticklabels=labels
            )
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title("Confusion Matrix")
            plt.xticks(rotation=45, ha='right')
            plt.yticks(rotation=0)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)  # FIX 6
            
            # Classification Report
            st.subheader("📋 Classification Report")
            report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
            report_df = pd.DataFrame(report).transpose()
            st.dataframe(report_df.round(4), use_container_width=True)
            
            # Store for export
            st.session_state.y_test = y_test
            st.session_state.y_pred = y_pred
            st.session_state.test_indices = y_test.index.tolist()
            
        except Exception as e:
            st.error(f"❌ Classification error: {str(e)}")
            import traceback
            st.error(f"Details: {traceback.format_exc()}")
    
    # ============================================
    # Predictions Section
    # ============================================
    st.header("🎯 Make Predictions")
    
    user_input = st.text_area("Enter ticket text for classification:", height=150)
    
    if user_input.strip():
        try:
            processed_input = preprocess_text(user_input)
            
            # FIX 4: Use session state variables
            if st.session_state.tfidf is not None:
                input_vector = st.session_state.tfidf.transform([processed_input])
                
                if label_col and st.session_state.clf is not None:
                    clf = st.session_state.clf
                    prediction = clf.predict(input_vector)[0]
                    
                    st.success(f"**Predicted Category:** {prediction}")
                    
                    # FIX 3: Handle predict_proba for different classifiers
                    if hasattr(clf, 'predict_proba'):
                        # Naive Bayes and Random Forest have predict_proba
                        probabilities = clf.predict_proba(input_vector)[0]
                        
                        if hasattr(clf, 'classes_'):
                            confidence_df = pd.DataFrame({
                                'Category': clf.classes_,
                                'Probability': probabilities
                            }).sort_values('Probability', ascending=False)
                            
                            fig, ax = plt.subplots(figsize=(10, 6))
                            colors = ['#2ca02c' if cat == prediction else '#1f77b4' 
                                     for cat in confidence_df['Category']]
                            ax.barh(confidence_df['Category'], confidence_df['Probability'], 
                                   color=colors, edgecolor='black')
                            ax.set_xlabel("Probability")
                            ax.set_title("Prediction Confidence")
                            ax.set_xlim(0, 1)
                            ax.grid(True, alpha=0.3, axis='x')
                            plt.tight_layout()
                            st.pyplot(fig, use_container_width=True)
                            plt.close(fig)
                            
                    elif hasattr(clf, 'decision_function'):
                        # FIX 3: LinearSVC uses decision_function instead
                        st.info("ℹ️ SVM shows decision scores (not probabilities)")
                        
                        decision_scores = clf.decision_function(input_vector)
                        
                        # Handle binary vs multiclass
                        if len(clf.classes_) == 2:
                            # Binary classification returns single score
                            score = decision_scores[0]
                            scores = np.array([-score, score])
                        else:
                            scores = decision_scores[0]
                        
                        confidence_df = pd.DataFrame({
                            'Category': clf.classes_,
                            'Score': scores
                        }).sort_values('Score', ascending=False)
                        
                        fig, ax = plt.subplots(figsize=(10, 6))
                        colors = ['#2ca02c' if cat == prediction else '#1f77b4' 
                                 for cat in confidence_df['Category']]
                        ax.barh(confidence_df['Category'], confidence_df['Score'], 
                               color=colors, edgecolor='black')
                        ax.set_xlabel("Decision Score")
                        ax.set_title("Prediction Scores (Higher = More Confident)")
                        ax.axvline(x=0, color='red', linestyle='--', alpha=0.5)
                        ax.grid(True, alpha=0.3, axis='x')
                        plt.tight_layout()
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)
                
                # Topic distribution for input - FIX 4: Use session state
                if st.session_state.lda is not None and st.session_state.count_vec is not None:
                    input_count = st.session_state.count_vec.transform([processed_input])
                    input_topics = st.session_state.lda.transform(input_count)[0]
                    
                    st.subheader("📚 Topic Distribution for Input")
                    topic_df = pd.DataFrame({
                        'Topic': [f"Topic {i+1}" for i in range(len(input_topics))],
                        'Probability': input_topics
                    }).sort_values('Probability', ascending=False)
                    
                    fig, ax = plt.subplots(figsize=(10, 6))
                    ax.bar(topic_df['Topic'], topic_df['Probability'], color='#ff7f0e', edgecolor='black')
                    ax.set_ylabel("Probability")
                    ax.set_title("Topic Distribution")
                    ax.set_ylim(0, 1)
                    ax.grid(True, alpha=0.3, axis='y')
                    plt.xticks(rotation=45, ha='right')
                    plt.tight_layout()
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
            else:
                st.warning("⚠️ Please process the dataset first by scrolling up.")
        
        except Exception as e:
            st.error(f"❌ Prediction error: {str(e)}")
            import traceback
            st.error(f"Details: {traceback.format_exc()}")
    
    # ============================================
    # FIX 5: Export Results - Fixed DataFrame mismatch
    # ============================================
    st.header("📥 Export Results")
    
    try:
        export_col1, export_col2 = st.columns(2)
        
        with export_col1:
            # Full dataset predictions
            if st.session_state.tfidf is not None and st.session_state.clf is not None:
                if st.button("🔄 Generate Full Dataset Predictions"):
                    with st.spinner("Generating predictions for all data..."):
                        full_predictions = st.session_state.clf.predict(st.session_state.tfidf_matrix)
                        
                        results_df = df[[text_col]].copy()
                        
                        if label_col:
                            results_df['Original_Label'] = df[label_col]
                        
                        results_df['Predicted_Label'] = full_predictions
                        
                        csv = results_df.to_csv(index=False)
                        st.download_button(
                            label="📊 Download Full Predictions",
                            data=csv,
                            file_name="ticket_predictions_full.csv",
                            mime="text/csv"
                        )
        
        with export_col2:
            # Test set results only
            if 'y_test' in st.session_state and st.session_state.y_test is not None:
                test_results_df = pd.DataFrame({
                    'Actual_Label': st.session_state.y_test.values,
                    'Predicted_Label': st.session_state.y_pred
                })
                
                test_csv = test_results_df.to_csv(index=False)
                st.download_button(
                    label="📊 Download Test Set Results",
                    data=test_csv,
                    file_name="ticket_predictions_test.csv",
                    mime="text/csv"
                )
        
        # Processed data export
        processed_df = df[[text_col]].copy()
        if label_col:
            processed_df['Label'] = df[label_col]
        processed_df['Processed_Text'] = df['processed_text']
        
        processed_csv = processed_df.to_csv(index=False)
        st.download_button(
            label="📄 Download Processed Data",
            data=processed_csv,
            file_name="processed_tickets.csv",
            mime="text/csv"
        )
            
    except Exception as e:
        st.warning(f"⚠️ Could not generate export: {str(e)}")

else:
    st.info("👈 Upload a CSV file with support tickets to begin")
    st.subheader("📝 Expected Format")
    st.markdown("""
    Your CSV should contain:
    - **Text Column**: Ticket descriptions, messages, or titles
    - **Optional Label Column**: Categories, priorities, or classifications
    
    Example:
    """)
    
    sample = pd.DataFrame({
        'ticket_text': [
            'Cannot login to my account',
            'Billing inquiry about recent charges',
            'Feature request for dark mode',
            'Website is down',
            'Password reset needed'
        ],
        'category': [
            'Technical Support',
            'Billing',
            'Feature Request',
            'Bug Report',
            'Account Management'
        ]
    })
    
    st.dataframe(sample, use_container_width=True, hide_index=True)

st.markdown("---")
st.markdown("<div style='text-align: center; font-size: 11px; color: #888;'>Ticket Classification | NLP | ML</div>", unsafe_allow_html=True)
import json
import os
import joblib
import numpy as np
import pandas as pd
import customtkinter as ctk
from tkinter import filedialog, messagebox
from pypdf import PdfReader
from scipy.sparse import csr_matrix, hstack, load_npz
from sklearn.metrics.pairwise import cosine_similarity

from utils import anonymize_and_tokenize, compute_skill_density, extract_years_experience

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

W_CLF = 0.40
W_RIDGE = 0.60


class ResumeAIApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Automated Resume Classification & Top-K Ranking System (v10 - 11 Classes)")
        self.geometry("1180x780")
        self.minsize(1020, 700)
        self.emb_model = None
        self.load_models_and_data()
        self.setup_ui()

    def load_models_and_data(self):
        with open("models/best_model_info.json", "r", encoding="utf-8") as f:
            self.model_info = json.load(f)

        with open("models/regression_calibration.json", "r", encoding="utf-8") as f:
            self.reg_cal = json.load(f)

        self.w_kw = float(self.reg_cal["similarity_weights"]["kw_coverage"])
        self.w_emb = float(self.reg_cal["similarity_weights"]["emb_cosine"])
        self.w_tfidf = float(self.reg_cal["similarity_weights"]["tfidf_cosine"])

        self.best_model_name = self.model_info["best_model_name"]
        self.best_feature_name = self.model_info["best_feature_name"]

        self.best_clf = joblib.load("models/best_classifier.joblib")
        self.le = joblib.load("models/label_encoder.joblib")
        self.reg_model = joblib.load("models/ridge_regressor.joblib")
        self.reg_scaler = joblib.load("models/reg_scaler.joblib")

        self.tfidf = joblib.load("features/tfidf_vectorizer.joblib")
        self.bow = joblib.load("features/bow_vectorizer.joblib")
        self.category_centroids = joblib.load("features/category_centroids.joblib")
        self.emb_category_centroids = joblib.load("features/emb_category_centroids.joblib")
        self.category_keywords = joblib.load("features/category_keywords.joblib")

        self.X_test_tfidf = load_npz("features/X_test_tfidf.npz")
        self.X_test_emb = np.load("features/X_test_emb.npy").astype(np.float32)
        self.test_meta = pd.read_parquet("features/meta_test.parquet")
        self.test_df = pd.read_parquet("test.parquet")
        self.test_token_sets = [set(str(t).split()) for t in self.test_df["cleaned_resume"].tolist()]

        if self.best_feature_name == "BoW":
            self.X_test_clf = load_npz("features/X_test_bow.npz").astype(np.float32)
        elif self.best_feature_name == "TF-IDF":
            self.X_test_clf = self.X_test_tfidf
        elif self.best_feature_name == "Dense Embeddings (MiniLM-Chunked)":
            self.X_test_clf = self.X_test_emb
        elif self.best_feature_name == "TF-IDF + Dense Embeddings":
            self.X_test_clf = hstack([self.X_test_tfidf, csr_matrix(self.X_test_emb)]).tocsr()
        else:
            raise ValueError(f"Unsupported feature set: {self.best_feature_name}")

        self.has_proba = hasattr(self.best_clf, "predict_proba")
        if self.has_proba:
            self.test_proba_matrix = self.best_clf.predict_proba(self.X_test_clf)
        else:
            self.test_pred_categories = self.le.inverse_transform(self.best_clf.predict(self.X_test_clf))

    def _encode_single_embedding(self, cleaned_text):
        if self.emb_model is None:
            import torch
            from sentence_transformers import SentenceTransformer
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.emb_model = SentenceTransformer("all-MiniLM-L6-v2", device=device)

        words = str(cleaned_text).split()
        if not words:
            return np.zeros((1, 384), dtype=np.float32)

        chunks = [" ".join(words[i : i + 220]) for i in range(0, len(words), 180)][:6]
        c_embs = self.emb_model.encode(chunks, batch_size=16, show_progress_bar=False, normalize_embeddings=True)
        mean_emb = np.mean(c_embs, axis=0)
        norm = np.linalg.norm(mean_emb)
        return (mean_emb / norm if norm > 0 else mean_emb).astype(np.float32).reshape(1, -1)

    def _transform_for_classifier(self, cleaned_text, emb_vec=None):
        if self.best_feature_name == "BoW":
            return self.bow.transform([cleaned_text]).astype(np.float32)
        if self.best_feature_name == "TF-IDF":
            return self.tfidf.transform([cleaned_text])
        if self.best_feature_name == "Dense Embeddings (MiniLM-Chunked)":
            return emb_vec if emb_vec is not None else self._encode_single_embedding(cleaned_text)
        if self.best_feature_name == "TF-IDF + Dense Embeddings":
            e = emb_vec if emb_vec is not None else self._encode_single_embedding(cleaned_text)
            return hstack([self.tfidf.transform([cleaned_text]), csr_matrix(e)]).tocsr()
        raise ValueError(f"Unsupported feature set: {self.best_feature_name}")

    def setup_ui(self):
        header_frame = ctk.CTkFrame(self, corner_radius=0, height=60)
        header_frame.pack(fill="x")
        ctk.CTkLabel(
            header_frame,
            text=f"AI Resume Classifier & Top-K Ranking (v10 — 11 Classes) | {self.best_model_name}",
            font=ctk.CTkFont(size=17, weight="bold"),
        ).pack(side="left", padx=20, pady=15)
        ctk.CTkOptionMenu(
            header_frame,
            values=["Dark", "Light"],
            command=ctk.set_appearance_mode,
            width=110,
        ).pack(side="right", padx=20, pady=15)

        self.tabview = ctk.CTkTabview(self, corner_radius=10)
        self.tabview.pack(fill="both", expand=True, padx=15, pady=15)
        self.tab_single = self.tabview.add("1. Single Resume Analyzer")
        self.tab_ranking = self.tabview.add("2. Top-5 Candidate Ranking")
        self.tab_metrics = self.tabview.add("3. Model Evaluation Metrics")

        self.build_single_tab()
        self.build_ranking_tab()
        self.build_metrics_tab()

    def build_single_tab(self):
        self.tab_single.grid_columnconfigure((0, 1), weight=1)
        self.tab_single.grid_rowconfigure(1, weight=1)

        left = ctk.CTkFrame(self.tab_single)
        left.grid(row=0, column=0, rowspan=2, sticky="nsew", padx=(0, 8), pady=5)
        left.grid_rowconfigure(6, weight=1)
        left.grid_columnconfigure(0, weight=1)

        btn_row = ctk.CTkFrame(left, fg_color="transparent")
        btn_row.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 5))
        ctk.CTkButton(btn_row, text="Upload Resume (PDF / TXT)", command=self.upload_file).pack(side="left", padx=(0, 10))
        ctk.CTkButton(btn_row, text="Clear", fg_color="#555555", hover_color="#444444", width=80, command=self.clear_single).pack(side="left")

        ctk.CTkLabel(left, text="Target Job Category:", font=ctk.CTkFont(weight="bold")).grid(row=1, column=0, sticky="w", padx=12, pady=(5, 0))
        cats = sorted(self.le.classes_.tolist())
        self.single_cat_dropdown = ctk.CTkOptionMenu(left, values=cats)
        self.single_cat_dropdown.set("IT & Tech" if "IT & Tech" in cats else cats[0])
        self.single_cat_dropdown.grid(row=2, column=0, sticky="ew", padx=10, pady=(2, 6))

        ctk.CTkLabel(
            left,
            text="Optional Job Description (leave empty to use Train-only category reference):",
            font=ctk.CTkFont(weight="bold"),
        ).grid(row=3, column=0, sticky="w", padx=12, pady=(2, 0))
        self.single_jd_textbox = ctk.CTkTextbox(left, wrap="word", height=95, font=ctk.CTkFont(size=12))
        self.single_jd_textbox.grid(row=4, column=0, sticky="ew", padx=10, pady=(2, 8))

        ctk.CTkLabel(left, text="Raw Resume Content:", font=ctk.CTkFont(weight="bold")).grid(row=5, column=0, sticky="w", padx=12, pady=(2, 0))
        self.resume_textbox = ctk.CTkTextbox(left, wrap="word", font=ctk.CTkFont(size=13))
        self.resume_textbox.grid(row=6, column=0, sticky="nsew", padx=10, pady=(2, 10))

        ctk.CTkButton(
            left,
            text="Analyze & Classify Resume",
            height=42,
            font=ctk.CTkFont(size=15, weight="bold"),
            command=self.analyze_single_resume,
        ).grid(row=7, column=0, sticky="ew", padx=10, pady=(0, 10))

        right = ctk.CTkFrame(self.tab_single)
        right.grid(row=0, column=1, rowspan=2, sticky="nsew", padx=(8, 0), pady=5)
        right.grid_rowconfigure(3, weight=1)
        right.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(right, text="Model Prediction Output (v10)", font=ctk.CTkFont(size=16, weight="bold")).grid(row=0, column=0, sticky="w", padx=15, pady=(12, 8))

        card = ctk.CTkFrame(right, corner_radius=8)
        card.grid(row=1, column=0, sticky="ew", padx=12, pady=5)
        self.pred_cat_lbl = ctk.CTkLabel(card, text="Predicted Domain:  --", font=ctk.CTkFont(size=18, weight="bold"), text_color="#4DA8DA")
        self.pred_cat_lbl.pack(anchor="w", padx=15, pady=(12, 4))
        self.target_match_lbl = ctk.CTkLabel(card, text="Target Domain Probability:  -- %", font=ctk.CTkFont(size=15, weight="bold"))
        self.target_match_lbl.pack(anchor="w", padx=15, pady=4)
        self.compat_lbl = ctk.CTkLabel(card, text="Compatibility Score (Ridge):  -- %", font=ctk.CTkFont(size=15, weight="bold"))
        self.compat_lbl.pack(anchor="w", padx=15, pady=4)
        self.sim_source_lbl = ctk.CTkLabel(card, text="Similarity:  --", font=ctk.CTkFont(size=12))
        self.sim_source_lbl.pack(anchor="w", padx=15, pady=2)
        self.kw_overlap_lbl = ctk.CTkLabel(card, text="Matched Keywords:  --", font=ctk.CTkFont(size=12), justify="left", wraplength=510)
        self.kw_overlap_lbl.pack(anchor="w", padx=15, pady=2)
        self.top3_lbl = ctk.CTkLabel(card, text="Top-3 Domains:  --", font=ctk.CTkFont(size=12), justify="left", wraplength=500)
        self.top3_lbl.pack(anchor="w", padx=15, pady=4)
        self.stats_lbl = ctk.CTkLabel(card, text="Experience: -- yrs  |  Skill Density: --  |  Valid Words: --", font=ctk.CTkFont(size=13))
        self.stats_lbl.pack(anchor="w", padx=15, pady=(4, 12))

        ctk.CTkLabel(right, text="Anonymized & Lemmatized Text (via utils.py):", font=ctk.CTkFont(weight="bold")).grid(row=2, column=0, sticky="w", padx=15, pady=(10, 2))
        self.anon_textbox = ctk.CTkTextbox(right, wrap="word", font=ctk.CTkFont(size=12))
        self.anon_textbox.grid(row=3, column=0, sticky="nsew", padx=12, pady=(2, 12))

    def upload_file(self):
        path = filedialog.askopenfilename(
            title="Select Resume File",
            filetypes=[("Supported Files", "*.pdf *.txt"), ("PDF Files", "*.pdf"), ("Text Files", "*.txt")],
        )
        if not path:
            return
        try:
            if path.lower().endswith(".pdf"):
                text = "\n".join((p.extract_text() or "") for p in PdfReader(path).pages)
            else:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()
            self.resume_textbox.delete("1.0", "end")
            self.resume_textbox.insert("1.0", text.strip())
        except Exception as e:
            messagebox.showerror("File Error", f"Could not read file:\n{e}")

    def clear_single(self):
        self.single_jd_textbox.delete("1.0", "end")
        self.resume_textbox.delete("1.0", "end")
        self.anon_textbox.delete("1.0", "end")
        self.pred_cat_lbl.configure(text="Predicted Domain:  --")
        self.target_match_lbl.configure(text="Target Domain Probability:  -- %")
        self.compat_lbl.configure(text="Compatibility Score (Ridge):  -- %")
        self.sim_source_lbl.configure(text="Similarity:  --")
        self.kw_overlap_lbl.configure(text="Matched Keywords:  --")
        self.top3_lbl.configure(text="Top-3 Domains:  --")
        self.stats_lbl.configure(text="Experience: -- yrs  |  Skill Density: --  |  Valid Words: --")

    def analyze_single_resume(self):
        raw_text = self.resume_textbox.get("1.0", "end").strip()
        if len(raw_text) < 20:
            messagebox.showwarning("Input Required", "Please paste resume text or upload a valid PDF/TXT file first.")
            return

        target_cat = self.single_cat_dropdown.get()
        custom_jd_raw = self.single_jd_textbox.get("1.0", "end").strip()

        cleaned_text, tokens = anonymize_and_tokenize(raw_text)
        self.anon_textbox.delete("1.0", "end")
        self.anon_textbox.insert("1.0", cleaned_text)

        emb_res = self._encode_single_embedding(cleaned_text)

        # 1. التصنيف عبر المصنّف المدرّب (LightGBM)
        X_clf = self._transform_for_classifier(cleaned_text, emb_vec=emb_res)
        pred_idx = self.best_clf.predict(X_clf)[0]
        predicted_domain = self.le.inverse_transform([pred_idx])[0]

        if self.has_proba:
            probs = self.best_clf.predict_proba(X_clf)[0]
            target_prob = float(probs[int(np.where(self.le.classes_ == target_cat)[0][0])]) * 100.0
            top3_str = "  |  ".join(
                [f"{i + 1}. {self.le.classes_[idx]} ({probs[idx] * 100:.1f}%)" for i, idx in enumerate(np.argsort(probs)[::-1][:3])]
            )
        else:
            target_prob = 100.0 if predicted_domain == target_cat else 0.0
            top3_str = f"1. {predicted_domain}"

        # 2. حساب الميزة الرابعة بنفس الأوزان المحفوظة في regression_calibration.json ثم التنبؤ عبر Ridge
        res_len = len(tokens)
        skill_density = compute_skill_density(cleaned_text)
        years_exp = extract_years_experience(raw_text)
        X_res_tfidf = self.tfidf.transform([cleaned_text])
        res_vocab = set(tokens)

        if custom_jd_raw:
            cleaned_jd, jd_tokens = anonymize_and_tokenize(custom_jd_raw)
            jd_vocab = set(jd_tokens)
            tfidf_sim = float(cosine_similarity(X_res_tfidf, self.tfidf.transform([cleaned_jd]))[0][0])
            emb_jd = self._encode_single_embedding(cleaned_jd)
            emb_sim = float(cosine_similarity(emb_res, emb_jd)[0][0])
            source_label = "Custom JD"
        else:
            jd_vocab = set(self.category_keywords.get(target_cat, []))
            tfidf_sim = float(cosine_similarity(X_res_tfidf, self.category_centroids[target_cat])[0][0])
            emb_sim = float(cosine_similarity(emb_res, self.emb_category_centroids[target_cat])[0][0])
            source_label = f"Train Ref ({target_cat})"

        matched_words = sorted(jd_vocab.intersection(res_vocab))
        kw_cov = (len(matched_words) / len(jd_vocab)) if jd_vocab else 0.0
        hybrid_sim = (self.w_kw * kw_cov) + (self.w_emb * emb_sim) + (self.w_tfidf * tfidf_sim)

        num_df = pd.DataFrame(
            [[res_len, skill_density, years_exp, hybrid_sim]],
            columns=["resume_length", "tech_skill_density", "years_experience", "hybrid_similarity"],
        )
        compat_score = float(np.clip(self.reg_model.predict(self.reg_scaler.transform(num_df))[0], 0, 100))

        preview = ", ".join(matched_words[:14])
        sim_text = f"{source_label} | KW Cov: {kw_cov * 100:.1f}% | Emb: {emb_sim:.3f} | TF-IDF: {tfidf_sim:.3f} | HybSim: {hybrid_sim:.3f}"
        kw_text = f"Matched Keywords: {len(matched_words)}/{len(jd_vocab)} ({kw_cov * 100:.1f}%) — {preview}"

        self.pred_cat_lbl.configure(text=f"Predicted Domain:  {predicted_domain}")
        self.target_match_lbl.configure(text=f"Target Domain Probability ({target_cat}):  {target_prob:.1f} %")
        self.compat_lbl.configure(text=f"Compatibility Score (Ridge):  {compat_score:.1f} %")
        self.sim_source_lbl.configure(text=sim_text)
        self.kw_overlap_lbl.configure(text=kw_text)
        self.top3_lbl.configure(text=f"Top-3 Domains:  {top3_str}")
        self.stats_lbl.configure(text=f"Experience: {years_exp:.1f} yrs  |  Skill Density: {skill_density:.3f}  |  Valid Words: {res_len}")

    def build_ranking_tab(self):
        self.tab_ranking.grid_columnconfigure(0, weight=1)
        self.tab_ranking.grid_rowconfigure(2, weight=1)

        top_bar = ctk.CTkFrame(self.tab_ranking)
        top_bar.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 5))
        top_bar.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(top_bar, text="Target Job Category:", font=ctk.CTkFont(weight="bold")).grid(row=0, column=0, padx=10, pady=10)
        cats = sorted(self.le.classes_.tolist())
        self.cat_dropdown = ctk.CTkOptionMenu(top_bar, values=cats, width=240)
        self.cat_dropdown.set("IT & Tech" if "IT & Tech" in cats else cats[0])
        self.cat_dropdown.grid(row=0, column=1, sticky="w", padx=5, pady=10)

        ctk.CTkLabel(top_bar, text="Optional Job Keywords:", font=ctk.CTkFont(weight="bold")).grid(row=1, column=0, padx=10, pady=(0, 10))
        self.rank_jd_entry = ctk.CTkEntry(top_bar, placeholder_text="Leave empty to use Train-only category reference, or enter keywords")
        self.rank_jd_entry.grid(row=1, column=1, sticky="ew", padx=5, pady=(0, 10))
        ctk.CTkButton(top_bar, text="Retrieve Top-5 Candidates", width=200, height=36, font=ctk.CTkFont(weight="bold"), command=self.run_top5_ranking).grid(row=1, column=2, padx=10, pady=(0, 10))

        self.rank_results_frame = ctk.CTkScrollableFrame(self.tab_ranking, label_text=f"Top-5 Ranked Candidates from Test Pool ({len(self.test_df):,} Resumes)")
        self.rank_results_frame.grid(row=1, column=0, sticky="ew", padx=10, pady=5)
        self.rank_results_frame.configure(height=230)

        self.candidate_preview = ctk.CTkTextbox(self.tab_ranking, wrap="word", font=ctk.CTkFont(size=12))
        self.candidate_preview.grid(row=2, column=0, sticky="nsew", padx=10, pady=(5, 10))
        self.candidate_preview.insert("1.0", "Click 'View Resume' on any ranked candidate above to inspect their anonymized profile...")

    def run_top5_ranking(self):
        target_cat = self.cat_dropdown.get()
        custom_jd = self.rank_jd_entry.get().strip()

        if custom_jd:
            cleaned_jd, jd_tokens = anonymize_and_tokenize(custom_jd)
            jd_set = set(jd_tokens)
            tfidf_sims = cosine_similarity(self.tfidf.transform([cleaned_jd]), self.X_test_tfidf).flatten()
            emb_jd = self._encode_single_embedding(cleaned_jd)
            emb_sims = cosine_similarity(emb_jd, self.X_test_emb).flatten()
        else:
            jd_set = set(self.category_keywords.get(target_cat, []))
            tfidf_sims = cosine_similarity(self.category_centroids[target_cat], self.X_test_tfidf).flatten()
            emb_sims = cosine_similarity(self.emb_category_centroids[target_cat], self.X_test_emb).flatten()

        kw_covs = np.array([len(jd_set.intersection(rs)) / len(jd_set) if jd_set else 0.0 for rs in self.test_token_sets], dtype=np.float32)
        hyb_sims = (self.w_kw * kw_covs) + (self.w_emb * emb_sims) + (self.w_tfidf * tfidf_sims)

        clf_match = self.test_proba_matrix[:, int(np.where(self.le.classes_ == target_cat)[0][0])] if self.has_proba else (self.test_pred_categories == target_cat).astype(float)

        reg_df = self.test_meta[["resume_length", "tech_skill_density", "years_experience"]].copy()
        reg_df["hybrid_similarity"] = hyb_sims
        hybrid_scores = (W_CLF * clf_match) + (W_RIDGE * (np.clip(self.reg_model.predict(self.reg_scaler.transform(reg_df)), 0, 100) / 100.0))

        for w in self.rank_results_frame.winfo_children():
            w.destroy()

        for rank, idx in enumerate(np.argsort(hybrid_scores)[::-1][:5], start=1):
            true_cat = self.test_meta["category"].iloc[idx]
            card = ctk.CTkFrame(self.rank_results_frame)
            card.pack(fill="x", padx=5, pady=4)
            info = (
                f"Rank #{rank}  |  Score: {hybrid_scores[idx]:.3f}  |  Domain: {true_cat}  |  "
                f"Exp: {self.test_meta['years_experience'].iloc[idx]:.1f} yrs  |  "
                f"Skill Density: {self.test_meta['tech_skill_density'].iloc[idx]:.3f}  |  "
                f"Words: {self.test_meta['resume_length'].iloc[idx]}"
            )
            ctk.CTkLabel(card, text=info, font=ctk.CTkFont(size=13, weight="bold")).pack(side="left", padx=12, pady=8)
            ctk.CTkButton(card, text="View Resume", width=110, command=lambda i=idx, r=rank, c=true_cat: self.show_candidate_resume(i, r, c)).pack(side="right", padx=10, pady=6)

    def show_candidate_resume(self, idx, rank, category):
        self.candidate_preview.delete("1.0", "end")
        self.candidate_preview.insert("1.0", f"=== Rank #{rank} | Category: {category} (Anonymized Profile) ===\n\n{self.test_df['cleaned_resume'].iloc[idx]}")

    def build_metrics_tab(self):
        self.tab_metrics.grid_columnconfigure(0, weight=1)
        self.tab_metrics.grid_rowconfigure(0, weight=1)
        box = ctk.CTkTextbox(self.tab_metrics, font=ctk.CTkFont(family="Consolas", size=13), wrap="none")
        box.grid(row=0, column=0, sticky="nsew", padx=12, pady=12)

        lines = [
            "================================================================================",
            "                 PROJECT v10 EVALUATION SUMMARY (11 Classes)",
            "================================================================================",
            f"Best Classifier : {self.best_model_name}",
            f"Feature Set     : {self.best_feature_name}",
            f"Classes         : {self.model_info.get('n_classes')}",
            f"Test Accuracy   : {self.model_info.get('test_accuracy')}",
            f"Test Bal Acc    : {self.model_info.get('test_balanced_accuracy')}",
            f"Test Macro F1   : {self.model_info.get('test_macro_f1')}",
            f"Test Top-3 Acc  : {self.model_info.get('test_top3_accuracy')}",
            f"Test Top-5 Acc  : {self.model_info.get('test_top5_accuracy')}",
            f"Sim Weights     : KW={self.w_kw:.2f} | Emb={self.w_emb:.2f} | TF-IDF={self.w_tfidf:.2f}",
            "",
        ]
        for title, path in [
            ("--- 1. CLASSIFICATION COMPARISON (VALIDATION SET) ---", "results/classification_validation_comparison.csv"),
            ("--- 2. COMPATIBILITY SCORE REGRESSION (TEST SET) ---", "results/regression_results.csv"),
            ("--- 3. CLUSTERING & BASELINE RANKING ---", "results/clustering_and_ranking_summary.csv"),
            ("--- 4. HYBRID TOP-5 RANKING (TEST SET) ---", "results/hybrid_ranking_summary.csv"),
        ]:
            if os.path.exists(path):
                lines.append(title)
                lines.append(pd.read_csv(path).to_string(index=False))
                lines.append("")

        box.insert("1.0", "\n".join(lines))
        box.configure(state="disabled")


if __name__ == "__main__":
    app = ResumeAIApp()
    app.mainloop()

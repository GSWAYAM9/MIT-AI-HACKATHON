#!/usr/bin/env python3
"""
challenge01_solution.py

Given a set of conversation logs (CSV/JSON), compute conversational performance insights:
 - Per-conversation metrics (duration, turns, user/agent counts, avg lengths)
 - Agent response times (user->agent), mean/median
 - Sentiment (VADER compound)
 - Filler-word counts
 - Top keywords per conversation (TF-IDF)
 - Aggregate KPIs and simple visual report

Usage:
    python challenge01_solution.py --input conversations.csv --output_dir out_dir
"""

import os
import argparse
import json
from datetime import timedelta
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
import matplotlib.pyplot as plt
from jinja2 import Template
import re

# -----------------------
# Utilities
# -----------------------
FILLER_WORDS = ["um", "uh", "like", "you know", "hmm", "erm", "ah"]

def parse_args():
    p = argparse.ArgumentParser(description="Conversational performance insights")
    p.add_argument("--input", "-i", required=True, help="Input CSV or JSON file with conversation logs")
    p.add_argument("--output_dir", "-o", required=True, help="Directory where outputs will be written")
    p.add_argument("--top_keywords", type=int, default=5, help="Top K keywords per conversation")
    return p.parse_args()

def load_data(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        df = pd.read_csv(path)
    elif ext in [".json", ".ndjson"]:
        df = pd.read_json(path, lines=(ext == ".ndjson"))
    else:
        raise ValueError("Unsupported file extension. Provide .csv or .json/.ndjson")
    expected = {"conversation_id", "timestamp", "speaker", "text"}
    if not expected.issubset(set(df.columns)):
        raise ValueError(f"Input file must contain columns: {expected}")
    # parse timestamps
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["speaker"] = df["speaker"].str.lower()
    # normalize text
    df["text"] = df["text"].fillna("").astype(str)
    return df.sort_values(["conversation_id", "timestamp"]).reset_index(drop=True)

def word_count(text):
    return len(re.findall(r"\w+", text))

def filler_count(text):
    t = text.lower()
    count = 0
    for fw in FILLER_WORDS:
        # word boundary match
        count += len(re.findall(r"\b" + re.escape(fw) + r"\b", t))
    return count

# -----------------------
# Conversational metrics
# -----------------------
def compute_response_times(messages):
    """
    messages: list of dicts with keys "timestamp" (pd.Timestamp) and "speaker"
    Return: list of response times (timedelta) for user->agent replies
    Strategy:
      - track last_user_time; when an agent message arrives and last_user_time is set,
        compute agent_time - last_user_time and reset last_user_time.
    """
    res_times = []
    last_user_time = None
    for m in messages:
        if m["speaker"] == "user":
            last_user_time = m["timestamp"]
        elif m["speaker"] == "agent":
            if last_user_time is not None:
                res = m["timestamp"] - last_user_time
                if res.total_seconds() >= 0:
                    res_times.append(res)
                last_user_time = None
            # else agent message without prior user message -> ignore for response time
    return res_times

def compute_per_conversation_metrics(df, top_k=5):
    analyzer = SentimentIntensityAnalyzer()
    conv_groups = df.groupby("conversation_id")
    per_conv = []

    # prepare corpus list for TF-IDF per conversation (we will compute keywords on agent+user combined text per conversation)
    convo_texts = {}
    for conv_id, group in conv_groups:
        texts = group["text"].tolist()
        convo_texts[conv_id] = " ".join([t for t in texts if t and not pd.isna(t)])

    # TF-IDF later: vectorize all convo_texts to extract top terms per conversation
    conv_ids = list(convo_texts.keys())
    corpus = [convo_texts[cid] for cid in conv_ids]
    if len(corpus) > 0:
        tfidf = TfidfVectorizer(stop_words="english", max_df=0.85, min_df=1, ngram_range=(1,2))
        tfidf_mat = tfidf.fit_transform(corpus)
        feature_names = np.array(tfidf.get_feature_names_out())
    else:
        tfidf_mat = None
        feature_names = np.array([])

    for conv_id, group in conv_groups:
        group = group.sort_values("timestamp")
        first_t = group["timestamp"].iloc[0]
        last_t = group["timestamp"].iloc[-1]
        duration = last_t - first_t
        total_turns = len(group)
        user_count = int((group["speaker"] == "user").sum())
        agent_count = int((group["speaker"] == "agent").sum())
        avg_user_len = None
        avg_agent_len = None

        user_texts = group[group["speaker"] == "user"]["text"].tolist()
        agent_texts = group[group["speaker"] == "agent"]["text"].tolist()

        if user_texts:
            avg_user_len = float(np.mean([word_count(t) for t in user_texts]))
        else:
            avg_user_len = 0.0
        if agent_texts:
            avg_agent_len = float(np.mean([word_count(t) for t in agent_texts]))
        else:
            avg_agent_len = 0.0

        # response times
        messages = group[["timestamp", "speaker"]].to_dict("records")
        res_times = compute_response_times(messages)
        res_secs = [rt.total_seconds() for rt in res_times] if res_times else []
        avg_res = float(np.mean(res_secs)) if res_secs else None
        med_res = float(np.median(res_secs)) if res_secs else None
        pct_slow = None
        if res_secs:
            pct_slow = float(np.mean([1 if s > 30 else 0 for s in res_secs]))  # percent responses > 30s

        # sentiment (use VADER compound avg)
        all_text = " ".join(group["text"].astype(str).tolist())
        vs = analyzer.polarity_scores(all_text)
        sentiment_compound = float(vs["compound"])

        # filler words
        total_fillers = sum([filler_count(t) for t in group["text"]])

        # top keywords via TF-IDF
        top_keywords = []
        if tfidf_mat is not None:
            row_index = conv_ids.index(conv_id)
            row = tfidf_mat[row_index].toarray().ravel()
            if row.sum() > 0:
                top_idx = np.argsort(row)[::-1][:top_k]
                top_keywords = feature_names[top_idx].tolist()

        per_conv.append({
            "conversation_id": conv_id,
            "start_time": first_t.isoformat(),
            "end_time": last_t.isoformat(),
            "duration_seconds": float(duration.total_seconds()),
            "total_turns": int(total_turns),
            "user_messages": int(user_count),
            "agent_messages": int(agent_count),
            "avg_user_words": avg_user_len,
            "avg_agent_words": avg_agent_len,
            "response_time_mean_s": avg_res,
            "response_time_median_s": med_res,
            "pct_responses_gt_30s": pct_slow,
            "sentiment_compound": sentiment_compound,
            "filler_word_count": int(total_fillers),
            "top_keywords": top_keywords
        })

    per_conv_df = pd.DataFrame(per_conv)
    return per_conv_df

# -----------------------
# Aggregation and report
# -----------------------
def aggregate_kpis(per_conv_df):
    out = {}
    if per_conv_df.empty:
        return out
    out["num_conversations"] = int(len(per_conv_df))
    out["avg_duration_s"] = float(per_conv_df["duration_seconds"].mean())
    out["median_duration_s"] = float(per_conv_df["duration_seconds"].median())
    out["avg_turns"] = float(per_conv_df["total_turns"].mean())
    # average of agent response means, ignoring None
    response_series = per_conv_df["response_time_mean_s"].dropna()
    out["avg_response_time_s"] = float(response_series.mean()) if not response_series.empty else None
    out["median_response_time_s"] = float(response_series.median()) if not response_series.empty else None
    out["avg_sentiment_compound"] = float(per_conv_df["sentiment_compound"].mean())
    out["top_5_slowest_conversations"] = per_conv_df.sort_values("response_time_mean_s", ascending=False).head(5)["conversation_id"].tolist()
    out["top_5_high_turns"] = per_conv_df.sort_values("total_turns", ascending=False).head(5)["conversation_id"].tolist()
    return out

def save_outputs(per_conv_df, summary, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    per_conv_df.to_csv(os.path.join(output_dir, "per_conversation_metrics.csv"), index=False)
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote outputs to {output_dir}")

def generate_simple_plots(per_conv_df, output_dir):
    # top 10 by response time mean
    df = per_conv_df.copy()
    df_rt = df.dropna(subset=["response_time_mean_s"]).sort_values("response_time_mean_s", ascending=False).head(10)
    if not df_rt.empty:
        plt.figure(figsize=(8,4))
        plt.barh(df_rt["conversation_id"].astype(str)[::-1], df_rt["response_time_mean_s"][::-1])
        plt.xlabel("Mean response time (s)")
        plt.title("Top conversations by mean agent response time")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "top_slowest_conversations.png"))
        plt.close()

    # sentiment distribution
    plt.figure(figsize=(6,4))
    plt.hist(df["sentiment_compound"].dropna(), bins=20)
    plt.xlabel("Sentiment compound")
    plt.title("Distribution of conversation-level sentiment (VADER compound)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "sentiment_distribution.png"))
    plt.close()

def generate_html_report(per_conv_df, summary, output_dir):
    template = Template("""
    <html>
      <head>
        <meta charset="utf-8" />
        <title>Conversational Insights Report</title>
        <style>
          body{font-family: Arial, Helvetica, sans-serif; padding:20px; background:#f7f9fc;}
          .card{background:#fff;padding:16px;margin-bottom:16px;border-radius:8px;box-shadow:0 2px 8px rgba(0,0,0,0.06);}
          h1{font-size:20px}
          table{width:100%;border-collapse:collapse;font-size:13px}
          th,td{padding:8px;border-bottom:1px solid #eee;text-align:left}
        </style>
      </head>
      <body>
        <h1>Conversational Performance Insights</h1>
        <div class="card">
          <h2>Summary KPIs</h2>
          <pre>{{ summary | tojson(indent=2) }}</pre>
        </div>

        <div class="card">
          <h2>Visuals</h2>
          <div>
            <img src="top_slowest_conversations.png" style="max-width:100%;height:auto" alt="slowest convs" />
          </div>
          <div>
            <img src="sentiment_distribution.png" style="max-width:100%;height:auto" alt="sentiment dist" />
          </div>
        </div>

        <div class="card">
          <h2>Per-conversation preview (top 20)</h2>
          <table>
            <thead><tr>
              <th>conversation_id</th><th>duration_s</th><th>turns</th><th>user_msgs</th><th>agent_msgs</th><th>avg_resp_s</th><th>sentiment</th><th>top_keywords</th>
            </tr></thead>
            <tbody>
            {% for r in rows %}
              <tr>
                <td>{{ r.conversation_id }}</td>
                <td>{{ "%.1f"|format(r.duration_seconds) }}</td>
                <td>{{ r.total_turns }}</td>
                <td>{{ r.user_messages }}</td>
                <td>{{ r.agent_messages }}</td>
                <td>{{ ("%.1f"|format(r.response_time_mean_s) if r.response_time_mean_s else "-") }}</td>
                <td>{{ "%.3f"|format(r.sentiment_compound) }}</td>
                <td>{{ r.top_keywords | join(", ") }}</td>
              </tr>
            {% endfor %}
            </tbody>
          </table>
        </div>
      </body>
    </html>
    """)
    html = template.render(summary=summary, rows=per_conv_df.sort_values("duration_seconds", ascending=False).head(20).to_dict("records"))
    open(os.path.join(output_dir, "report.html"), "w", encoding="utf-8").write(html)
    print("Generated HTML report")

# -----------------------
# Main
# -----------------------
def main():
    args = parse_args()
    df = load_data(args.input)
    per_conv_df = compute_per_conversation_metrics(df, top_k=args.top_keywords)
    summary = aggregate_kpis(per_conv_df)
    save_outputs(per_conv_df, summary, args.output_dir)
    generate_simple_plots(per_conv_df, args.output_dir)
    generate_html_report(per_conv_df, summary, args.output_dir)
    print("All done. Check the output directory for CSV, JSON, PNGs and report.html")

if __name__ == "__main__":
    main()


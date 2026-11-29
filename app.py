import csv
import os
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Transaction Monitor', layout='wide')

# ---- settings for the protections added to this copy of the app ----
FEEDBACK_LOG = 'feedback_log.csv'            # where reviewer decisions are saved
LOG_COLUMNS = ['logged_at', 'transaction_id', 'score', 'cutoff', 'decision']
FRAUD, NOT_FRAUD = 'Marked as fraud', 'Not marked as fraud'
MIN_DECISIONS = 20                           # fewer decisions than this = percentages unreliable
STREAM_COLUMNS = ['transaction_id', 'amount', 'customer_typical_amount',
                  'transactions_last_hour', 'minutes_since_previous', 'account_age_days']

# ---- load the trained model (made in the Colab notebook) ----
try:
    bundle = joblib.load('model.joblib')
    model = bundle['model']
    history_scores = np.asarray(bundle['history_scores'])
    features = bundle['features']
except Exception as e:
    st.title('Transaction Monitor')
    st.error('The scoring model could not be loaded, so no transaction can be checked. '
             'Make sure model.joblib is in the same folder as app.py and was saved with the '
             'scikit-learn version in requirements.txt, then restart the app. '
             f'(Details: {e})')
    st.stop()

# ---- session memory: keeps the flagged list and decisions between clicks ----
for key, default in {'flagged': [], 'unscored': [], 'decisions': [], 'decided_ids': set(),
                     'received': 0, 'total': 0, 'finished': False,
                     'summary': None, 'save_error': None}.items():
    if key not in st.session_state:
        st.session_state[key] = default
ss = st.session_state


def score(amount, typical, last_hour, gap, age):
    """Return (score, problem). If a transaction cannot be scored reliably, score is None
    and problem says why. A transaction that cannot be scored is never treated as 'ok'."""
    try:
        vals = [float(v) for v in (amount, typical, last_hour, gap, age)]
    except (TypeError, ValueError):
        return None, 'one of the values is not a number'
    if not np.all(np.isfinite(vals)):
        return None, 'one of the values is missing'
    amount, typical, last_hour, gap, age = vals
    if amount <= 0 or typical <= 0:
        return None, 'amount and typical amount must be above zero'
    if last_hour < 0 or gap < 0 or age < 0:
        return None, 'a count or time value is negative'
    row = pd.DataFrame([{
        'log_amount': np.log1p(amount),
        'amount_ratio': amount / typical,
        'transactions_last_hour': last_hour,
        'log_gap': np.log1p(gap),
        'log_age': np.log1p(age),
    }])[features]
    try:
        s = float(-model.score_samples(row)[0])
    except Exception:
        return None, 'the model could not score it'
    if not np.isfinite(s):
        return None, 'the model returned no score'
    return s, None


def money(x):
    try:
        return f'${float(x):,.2f}'
    except (TypeError, ValueError):
        return str(x)


def flagged_frame(items):
    """Flagged transactions as a table, in the order they arrived."""
    return pd.DataFrame([{
        'Transaction': f['id'], 'Amount ($)': f['amount'], 'Typical ($)': f['typical'],
        'Transactions last hour': f['last_hour'], 'Score': round(f['score'], 3),
    } for f in items])


def order_warning(items):
    """Protection 1: detect a review list that is not sorted highest score first."""
    scores = [f['score'] for f in items]
    if len(scores) < 2 or scores == sorted(scores, reverse=True):
        return None
    top = max(items, key=lambda f: f['score'])
    return ('**The scores below may not be sorted from highest to lowest.** Transactions are listed in the '
            'order they arrived, so the most urgent one may not be at the top. Reviewers should work in '
            'order of importance (highest score first), not top to bottom. Tip: click the "Score" column '
            f'header to sort. Highest score so far: {top["id"]} ({top["score"]:.3f}).')


# ---- feedback log helpers ----
def write_log(rows):
    """Append decisions to the log file. Returns None on success or an error message."""
    try:
        is_new = not os.path.exists(FEEDBACK_LOG) or os.path.getsize(FEEDBACK_LOG) == 0
        with open(FEEDBACK_LOG, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS, extrasaction='ignore')
            if is_new:
                writer.writeheader()
            writer.writerows(rows)
        return None
    except OSError as e:
        return str(e)


def save_unsaved():
    """Try to write every decision that is not on disk yet."""
    unsaved = [d for d in ss.decisions if not d['saved']]
    if not unsaved:
        return
    err = write_log(unsaved)
    if err is None:
        for d in unsaved:
            d['saved'] = True
    ss.save_error = err


def load_log():
    """Return (all decisions, problem). Includes decisions not yet written to disk."""
    frames, problem = [], None
    if os.path.exists(FEEDBACK_LOG):
        try:
            disk = pd.read_csv(FEEDBACK_LOG)
            if not set(LOG_COLUMNS) <= set(disk.columns):
                raise ValueError('unexpected columns')
            frames.append(disk[LOG_COLUMNS])
        except Exception:
            problem = (f'{FEEDBACK_LOG} could not be read, so earlier decisions are missing from the '
                       f'figures below. Check that the file is a valid CSV with the columns '
                       f'{", ".join(LOG_COLUMNS)}, or move it aside to start a fresh log.')
    unsaved = [d for d in ss.decisions if not d['saved']]
    if unsaved:
        frames.append(pd.DataFrame(unsaved, columns=LOG_COLUMNS))
    if not frames:
        return pd.DataFrame(columns=LOG_COLUMNS), problem
    df = pd.concat(frames, ignore_index=True)
    # a transaction that was decided twice (for example, a replayed feed) counts once
    return df.drop_duplicates('transaction_id', keep='last').reset_index(drop=True), problem


# ---- sidebar: the review budget ----
st.title('Transaction Monitor')
st.write('Each new transaction is scored by Isolation Forest. '
         'If the score is above the cutoff, it goes to review.')

pct = st.sidebar.slider('Send this share of transactions to review (%)', 1, 10, 4)
cutoff = np.percentile(history_scores, 100 - pct)
st.sidebar.write(f'Score cutoff: **{cutoff:.3f}**')
st.sidebar.caption('The cutoff is set from past transactions: '
                   'a transaction scoring above it is more unusual than the top '
                   f'{pct}% of history.')

tab1, tab2, tab3 = st.tabs(['Check one transaction', 'Live stream', 'Review decisions'])

# ---- tab 1: type in one transaction ----
with tab1:
    c1, c2 = st.columns(2)
    amount = c1.number_input('Amount ($)', min_value=1.0, value=60.0)
    typical = c1.number_input("Customer's typical amount ($)", min_value=1.0, value=50.0)
    last_hour = c1.number_input('Transactions in the last hour', min_value=0, value=1)
    gap = c2.number_input('Minutes since previous transaction', min_value=0.0, value=120.0)
    age = c2.number_input('Account age (days)', min_value=0, value=700)

    if st.button('Score this transaction'):
        s, problem = score(amount, typical, last_hour, gap, age)
        if s is None:
            st.warning(f'This transaction could not be scored: {problem}. '
                       'It has NOT been cleared. Correct the values above and score it again.')
        else:
            if s > cutoff:
                st.error(f'REVIEW  (score {s:.3f}, cutoff {cutoff:.3f})')
            else:
                st.success(f'OK  (score {s:.3f}, cutoff {cutoff:.3f})')
            share = (history_scores < s).mean() * 100
            st.write(f'This is more unusual than {share:.0f}% of past transactions.')


# ---- tab 2: transactions arriving one by one ----
def show_sent_to_review(counts, header, note, table):
    """Draw the counts line and the 'Sent to review' list (with its ordering note)."""
    if ss.total:
        counts.write(f'Received **{ss.received}** of {ss.total}.  Sent to review: **{len(ss.flagged)}**')
    if ss.flagged:
        header.subheader('Sent to review')
        warning = order_warning(ss.flagged)
        if warning:
            note.warning(warning)
        table.dataframe(flagged_frame(ss.flagged), hide_index=True)


def run_stream(pause, box, counts, header, note, table):
    try:
        stream = pd.read_csv('new_transactions.csv')
    except Exception:
        st.error('The transaction feed (new_transactions.csv) could not be read, so nothing was '
                 'scored. Check that the file is next to app.py and is a valid CSV, then press '
                 '"Start the stream" again.')
        return
    missing = [c for c in STREAM_COLUMNS if c not in stream.columns]
    if missing:
        st.error(f'The transaction feed is missing required columns: {", ".join(missing)}. '
                 'Nothing was scored. Fix the file header and press "Start the stream" again.')
        return

    # start a clean list for this stream
    ss.flagged, ss.unscored, ss.decided_ids = [], [], set()
    ss.received, ss.total, ss.finished, ss.summary = 0, len(stream), False, None

    for i, r in stream.iterrows():
        s, problem = score(r['amount'], r['customer_typical_amount'],
                           r['transactions_last_hour'], r['minutes_since_previous'],
                           r['account_age_days'])
        tid = r['transaction_id']
        if s is None:
            ss.unscored.append({'Transaction': tid, 'Problem': problem})
            box.warning(f'{tid}: could not be scored ({problem})  ->  NOT cleared, check manually')
        elif s > cutoff:
            ss.flagged.append({'id': tid, 'amount': r['amount'],
                               'typical': r['customer_typical_amount'],
                               'last_hour': r['transactions_last_hour'],
                               'score': s, 'cutoff': float(cutoff)})
            box.error(f'{tid}: {money(r["amount"])}  ->  REVIEW (score {s:.3f})')
        else:
            box.info(f'{tid}: {money(r["amount"])}  ->  ok (score {s:.3f})')
        ss.received = i + 1
        show_sent_to_review(counts, header, note, table)
        time.sleep(pause)
    ss.finished = True

    # at the end, look at the answer key (demo data only)
    if 'needs_review' in stream.columns:
        answer = stream.drop_duplicates('transaction_id').set_index('transaction_id')['needs_review']
        hits = sum(int(answer.get(f['id'], 0)) for f in ss.flagged)
        ss.summary = (f'Done. {len(ss.flagged)} transactions were sent to review, '
                      f'and {hits} of them really needed review. '
                      f'In total, {int(answer.sum())} transactions needed review.')
    st.rerun()   # refresh so every tab reflects the finished stream


with tab2:
    st.write('Press the button. The app receives the new transactions one at a time '
             'and scores each one as it arrives.')
    speed = st.select_slider('Speed', options=['Slow', 'Medium', 'Fast'], value='Medium')
    pause = {'Slow': 0.5, 'Medium': 0.15, 'Fast': 0.02}[speed]

    waiting = [f for f in ss.flagged if f['id'] not in ss.decided_ids]
    if waiting:
        st.info(f'{len(waiting)} transaction(s) from the last stream still need a decision. Record them in '
                'the "Review decisions" tab (or discard them there) before starting a new stream, so no '
                'decisions are lost.')
    start = st.button('Start the stream', key='start_stream', disabled=bool(waiting))

    box, counts, header, note, table = (st.empty() for _ in range(5))
    if start and waiting:   # the button can still be clicked right after a stream ends
        st.warning('Record or discard the waiting transactions in the "Review decisions" tab first, '
                   'then press "Start the stream" again.')
    elif start:
        run_stream(pause, box, counts, header, note, table)
    else:
        show_sent_to_review(counts, header, note, table)

    # status messages: a stream that did not finish or had bad rows must not look clean
    if ss.total and not ss.finished:
        st.warning(f'The stream stopped after {ss.received} of {ss.total} transactions, usually because a '
                   f'setting was changed while it was running. The other {ss.total - ss.received} '
                   'transactions were NOT scored and are not cleared. Press "Start the stream" to run the '
                   'full feed again.')
    elif ss.finished and ss.summary:
        st.success(ss.summary)
    if ss.unscored:
        st.warning(f'{len(ss.unscored)} transaction(s) could not be scored and were NOT marked ok. '
                   'Send them to a reviewer manually and correct the source data.')
        st.dataframe(pd.DataFrame(ss.unscored), hide_index=True)
    if waiting:
        st.warning(f'**Action needed:** {len(waiting)} transaction(s) were sent to review and still need a '
                   'decision. Open the "Review decisions" tab and mark each one.')


# ---- tab 3: reviewers record their decision on each flagged transaction ----
with tab3:
    st.subheader('Review decisions')
    notice = ss.pop('notice', None)
    if notice:
        getattr(st, notice[0])(notice[1])

    pending = [f for f in ss.flagged if f['id'] not in ss.decided_ids]
    if not ss.flagged:
        st.info('Nothing to decide yet. Run the Live stream first; transactions sent to review will '
                'appear here.')
    elif pending:
        st.warning(f'**Please record a decision for each transaction below ({len(pending)} waiting).** '
                   f'Choose "{FRAUD}" or "{NOT_FRAUD}" in the Decision column, then press "Save '
                   'decisions". Your decisions are how the team finds out whether the flags are useful. '
                   'Please wait for the stream to finish before deciding, because changing anything '
                   'while it runs stops it.')
        warning = order_warning(pending)
        if warning:
            st.warning(warning)
        frame = flagged_frame(pending)
        frame['Decision'] = pd.Series([None] * len(frame), dtype='object')
        edited = st.data_editor(
            frame, hide_index=True,
            disabled=[c for c in frame.columns if c != 'Decision'],
            column_config={'Decision': st.column_config.SelectboxColumn('Decision', options=[FRAUD, NOT_FRAUD])},
            key=f'decision_editor_{len(ss.decisions)}')   # new key after each save, so old edits never carry over
        b1, b2, _ = st.columns([1, 1.6, 4])
        if b1.button('Save decisions', key='save_decisions'):
            chosen = edited[edited['Decision'].isin([FRAUD, NOT_FRAUD])]
            if chosen.empty:
                st.warning(f'No decisions to save yet. In the Decision column, choose "{FRAUD}" or '
                           f'"{NOT_FRAUD}" for at least one transaction, then press Save again.')
            else:
                by_id = {f['id']: f for f in pending}
                now = datetime.now().isoformat(timespec='seconds')
                for _, row in chosen.iterrows():
                    f = by_id[row['Transaction']]
                    ss.decisions.append({'logged_at': now, 'transaction_id': f['id'],
                                         'score': round(f['score'], 4), 'cutoff': round(f['cutoff'], 4),
                                         'decision': row['Decision'], 'saved': False})
                    ss.decided_ids.add(f['id'])
                save_unsaved()
                if ss.save_error:
                    ss.notice = ('warning', f'{len(chosen)} decision(s) were recorded for this session but '
                                            'could not be saved to disk. See the red message below.')
                else:
                    ss.notice = ('success', f'Saved {len(chosen)} decision(s). '
                                            f'{len(pending) - len(chosen)} still waiting.')
                st.rerun()
        if b2.button(f'Discard {len(pending)} undecided', key='discard',
                     help='Removes these transactions from the list without recording a decision.'):
            ss.flagged = [f for f in ss.flagged if f['id'] in ss.decided_ids]
            st.rerun()
    else:
        st.success('Every transaction sent to review has a recorded decision. Thank you.')

    # decisions that could not be written to disk
    unsaved = [d for d in ss.decisions if not d['saved']]
    if unsaved:
        st.error(f'{len(unsaved)} decision(s) could not be written to {FEEDBACK_LOG} ({ss.save_error}). They '
                 'exist only in this browser session and will be lost if you close the page. Press "Retry '
                 'saving" (check the app has permission to write to its folder), or download the log below '
                 'and send it to whoever owns the decision records.')
        if st.button('Retry saving', key='retry_save'):
            save_unsaved()
            st.rerun()

    # simple read-out of what the decisions say about the flags
    st.subheader('What the decisions show')
    log, problem = load_log()
    if problem:
        st.warning(problem)
    n = len(log)
    if n == 0:
        st.info('No decisions are recorded yet, so the app cannot say whether its flags are useful.')
    else:
        fraud = int((log['decision'] == FRAUD).sum())
        m1, m2, m3 = st.columns(3)
        m1.metric('Decisions recorded', n)
        m2.metric(FRAUD, fraud)
        m3.metric('Share of flags marked as fraud', f'{fraud / n:.0%}')
        if n < MIN_DECISIONS:
            st.warning(f'Only {n} decision(s) so far. Percentages based on fewer than {MIN_DECISIONS} are '
                       'unreliable, so do not change the review share in the sidebar yet. Keep recording '
                       'decisions.')
        elif fraud / n < 0.5:
            st.warning('Fewer than half of the flagged transactions were marked as fraud, so reviewers are '
                       'spending most of their time on false alarms. Try lowering the review share in the '
                       'sidebar, then check again after the next batch.')
        elif fraud / n > 0.9:
            st.warning('Almost every flagged transaction was marked as fraud. Real fraud may be sitting just '
                       'below the cutoff. Try raising the review share in the sidebar and compare.')
        st.caption('These figures cover flagged transactions only. Transactions marked ok are not reviewed, '
                   'so missed fraud cannot be measured from this log.')
        st.download_button('Download decision log', log.to_csv(index=False),
                           file_name='feedback_log.csv', mime='text/csv')

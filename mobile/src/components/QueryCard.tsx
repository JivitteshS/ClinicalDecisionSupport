/**
 * QueryCard — structured clinical answer display.
 *
 * Shows CLASSIFICATION (colour-coded by severity), KEY SIGNS, ACTION, CITATION,
 * and a collapsible list of retrieved IMCI passages.
 */
import React, { useState } from 'react';
import {
  View, Text, TouchableOpacity, StyleSheet,
} from 'react-native';
import type { Passage } from '../services/api';

interface Props {
  classification: string;
  keySigns:       string;
  action:         string;
  citation:       string;
  passages:       Passage[];
  latencyS:       number;
}

function severityStyle(classification: string) {
  const c = classification.toUpperCase();
  if (c.includes('SEVERE') || c.includes('VERY SEVERE')) return styles.classSevere;
  if (c.includes('PNEUMONIA') || c.includes('SOME') ||
      c.includes('PERSISTENT') || c.includes('DYSENTERY'))  return styles.classWarn;
  return styles.classOk;
}

export default function QueryCard({
  classification, keySigns, action, citation, passages, latencyS,
}: Props) {
  const [showPassages, setShowPassages] = useState(false);

  return (
    <View style={styles.card}>

      {/* Classification ────────────────────────────────────────────────────── */}
      <View style={styles.field}>
        <Text style={styles.label}>CLASSIFICATION</Text>
        <Text style={[styles.classValue, severityStyle(classification)]}>
          {classification || '—'}
        </Text>
      </View>

      {/* Key Signs ─────────────────────────────────────────────────────────── */}
      <View style={styles.field}>
        <Text style={styles.label}>KEY SIGNS</Text>
        <Text style={styles.value}>{keySigns || '—'}</Text>
      </View>

      {/* Action ─────────────────────────────────────────────────────────────── */}
      <View style={styles.field}>
        <Text style={styles.label}>ACTION</Text>
        <Text style={styles.value}>{action || '—'}</Text>
      </View>

      {/* Citation ───────────────────────────────────────────────────────────── */}
      <View style={styles.field}>
        <Text style={styles.label}>CITATION</Text>
        <Text style={styles.citation}>{citation || '—'}</Text>
      </View>

      {/* Latency ────────────────────────────────────────────────────────────── */}
      <Text style={styles.meta}>
        ⏱ {latencyS}s · {passages.length} passages
      </Text>

      {/* Passages toggle ────────────────────────────────────────────────────── */}
      {passages.length > 0 && (
        <TouchableOpacity
          style={styles.toggleBtn}
          onPress={() => setShowPassages(v => !v)}
        >
          <Text style={styles.toggleText}>
            {showPassages ? 'Hide passages ▲' : `Show passages (${passages.length}) ▼`}
          </Text>
        </TouchableOpacity>
      )}

      {showPassages && passages.map((p, i) => (
        <View key={i} style={styles.passage}>
          <Text style={styles.passageHeader}>
            [{i + 1}] p{p.page} — {p.classification ?? 'chunk'}
            {'  '}rerank {p.rerank_score.toFixed(2)}
          </Text>
          <Text style={styles.passageText} numberOfLines={5}>
            {p.text}
          </Text>
        </View>
      ))}

      {/* Disclaimer ─────────────────────────────────────────────────────────── */}
      <View style={styles.disclaimer}>
        <Text style={styles.disclaimerText}>
          ⚠ For clinical decision support only. Always verify with a clinician.
        </Text>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  card: {
    backgroundColor: '#fff',
    borderRadius:    14,
    padding:         16,
    marginTop:       12,
    shadowColor:     '#000',
    shadowOpacity:   0.08,
    shadowRadius:    8,
    elevation:       3,
  },

  field:      { marginBottom: 10 },
  label:      { fontSize: 10, fontWeight: '700', color: '#6b7280',
                textTransform: 'uppercase', letterSpacing: 0.8, marginBottom: 2 },
  value:      { fontSize: 14, color: '#111', lineHeight: 20 },
  citation:   { fontSize: 13, color: '#2563eb', fontStyle: 'italic' },

  classValue:  { fontSize: 15, fontWeight: '800', lineHeight: 22 },
  classSevere: { color: '#dc2626' },
  classWarn:   { color: '#d97706' },
  classOk:     { color: '#16a34a' },

  meta:        { fontSize: 11, color: '#9ca3af', textAlign: 'right', marginTop: 4 },

  toggleBtn:  { marginTop: 8 },
  toggleText: { color: '#2563eb', fontSize: 13 },

  passage: {
    backgroundColor: '#f0f6ff',
    borderLeftWidth: 3,
    borderLeftColor: '#93c5fd',
    borderRadius:    6,
    padding:         8,
    marginTop:       6,
  },
  passageHeader: { fontSize: 10, color: '#4b5563', fontWeight: '600', marginBottom: 3 },
  passageText:   { fontSize: 12, color: '#374151', lineHeight: 17 },

  disclaimer: {
    backgroundColor: '#fff8e1',
    borderRadius:     6,
    padding:          8,
    marginTop:        12,
  },
  disclaimerText: { fontSize: 11, color: '#92400e' },
});

/**
 * HomeScreen — main query interface.
 * Uses the new /ask endpoint and displays structured clinical answers.
 */
import React, { useState, useRef } from 'react';
import {
  View, Text, TextInput, TouchableOpacity,
  ScrollView, ActivityIndicator,
  KeyboardAvoidingView, Platform, Alert, StyleSheet,
} from 'react-native';

import QuickPrompts from '../components/QuickPrompts';
import QueryCard    from '../components/QueryCard';
import { askQuestion, type AskResponse } from '../services/api';

export default function HomeScreen() {
  const [input,    setInput]    = useState('');
  const [loading,  setLoading]  = useState(false);
  const [response, setResponse] = useState<AskResponse | null>(null);
  const scrollRef = useRef<ScrollView>(null);

  const handleQuery = async (question: string) => {
    const q = question.trim();
    if (!q) return;

    setInput(q);
    setLoading(true);
    setResponse(null);

    try {
      const res = await askQuestion(q);
      setResponse(res);
      setTimeout(() => scrollRef.current?.scrollToEnd({ animated: true }), 200);
    } catch (err: any) {
      Alert.alert(
        'Connection Error',
        `Could not reach the backend.\n\n${err.message}\n\n`
        + 'Go to Settings and update the server IP/port.',
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <KeyboardAvoidingView
      style={styles.flex}
      behavior={Platform.OS === 'ios' ? 'padding' : 'height'}
    >
      <ScrollView
        ref={scrollRef}
        style={styles.flex}
        contentContainerStyle={styles.content}
        keyboardShouldPersistTaps="handled"
      >
        {/* Header */}
        <View style={styles.header}>
          <Text style={styles.headerTitle}>Clinical Decision Support</Text>
          <Text style={styles.headerSub}>IMCI · Evidence-based · Phase 1</Text>
        </View>

        {/* Quick prompts */}
        <Text style={styles.sectionLabel}>Common queries</Text>
        <QuickPrompts onSelect={handleQuery} />

        {/* Input */}
        <View style={styles.inputRow}>
          <TextInput
            style={styles.input}
            placeholder="Ask a clinical question …"
            placeholderTextColor="#aaa"
            value={input}
            onChangeText={setInput}
            multiline
            returnKeyType="send"
            onSubmitEditing={() => handleQuery(input)}
          />
          <TouchableOpacity
            style={[styles.sendBtn, loading && styles.sendBtnDisabled]}
            onPress={() => handleQuery(input)}
            disabled={loading}
          >
            <Text style={styles.sendBtnText}>Ask</Text>
          </TouchableOpacity>
        </View>

        {/* Loading */}
        {loading && (
          <View style={styles.loadingRow}>
            <ActivityIndicator color="#2563eb" />
            <Text style={styles.loadingText}>Thinking …</Text>
          </View>
        )}

        {/* Structured answer */}
        {response && (
          <QueryCard
            classification={response.classification}
            keySigns={response.key_signs}
            action={response.action}
            citation={response.citation}
            passages={response.passages}
            latencyS={response.latency_s}
          />
        )}
      </ScrollView>
    </KeyboardAvoidingView>
  );
}

const styles = StyleSheet.create({
  flex:    { flex: 1, backgroundColor: '#f5f7ff' },
  content: { padding: 16, paddingBottom: 40 },

  header: { alignItems: 'center', paddingVertical: 20 },
  headerTitle: { fontSize: 22, fontWeight: '700', color: '#1e3a5f' },
  headerSub:   { marginTop: 4, fontSize: 12, color: '#6b7280' },

  sectionLabel: { fontSize: 13, fontWeight: '600', color: '#374151', marginBottom: 2 },

  inputRow: { flexDirection: 'row', marginTop: 16, alignItems: 'flex-end', gap: 8 },
  input: {
    flex: 1, backgroundColor: '#fff', borderRadius: 10,
    borderWidth: 1, borderColor: '#d1d5db',
    padding: 12, fontSize: 14, color: '#111', maxHeight: 120,
  },
  sendBtn:         { backgroundColor: '#2563eb', borderRadius: 10,
                     paddingVertical: 12, paddingHorizontal: 18 },
  sendBtnDisabled: { backgroundColor: '#93c5fd' },
  sendBtnText:     { color: '#fff', fontWeight: '700', fontSize: 14 },

  loadingRow:  { flexDirection: 'row', alignItems: 'center', marginTop: 20, gap: 10 },
  loadingText: { color: '#6b7280', fontSize: 14 },
});

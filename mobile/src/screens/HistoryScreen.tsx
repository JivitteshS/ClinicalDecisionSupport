/**
 * HistoryScreen — shows the last 50 queries stored locally on the device.
 * All data stays on-device (AsyncStorage) — nothing is sent to any server.
 */
import React, { useEffect, useState, useCallback } from 'react';
import {
  View,
  Text,
  FlatList,
  TouchableOpacity,
  StyleSheet,
  Alert,
} from 'react-native';
import AsyncStorage from '@react-native-async-storage/async-storage';
import { useFocusEffect } from '@react-navigation/native';

const HISTORY_KEY   = '@cds:history';
const MAX_HISTORY   = 50;

export interface HistoryEntry {
  id:        string;
  question:  string;
  answer:    string;
  timestamp: number;
}

export async function saveToHistory(question: string, answer: string): Promise<void> {
  const raw     = await AsyncStorage.getItem(HISTORY_KEY);
  const history: HistoryEntry[] = raw ? JSON.parse(raw) : [];
  const entry: HistoryEntry = {
    id:        Date.now().toString(),
    question,
    answer,
    timestamp: Date.now(),
  };
  const updated = [entry, ...history].slice(0, MAX_HISTORY);
  await AsyncStorage.setItem(HISTORY_KEY, JSON.stringify(updated));
}

export default function HistoryScreen() {
  const [history, setHistory] = useState<HistoryEntry[]>([]);

  const load = async () => {
    const raw = await AsyncStorage.getItem(HISTORY_KEY);
    setHistory(raw ? JSON.parse(raw) : []);
  };

  useFocusEffect(useCallback(() => { load(); }, []));

  const clearAll = () =>
    Alert.alert('Clear history?', 'This cannot be undone.', [
      { text: 'Cancel', style: 'cancel' },
      {
        text: 'Clear',
        style: 'destructive',
        onPress: async () => {
          await AsyncStorage.removeItem(HISTORY_KEY);
          setHistory([]);
        },
      },
    ]);

  const renderItem = ({ item }: { item: HistoryEntry }) => (
    <View style={styles.card}>
      <Text style={styles.question}>{item.question}</Text>
      <Text style={styles.answer} numberOfLines={3}>{item.answer}</Text>
      <Text style={styles.time}>{new Date(item.timestamp).toLocaleString()}</Text>
    </View>
  );

  return (
    <View style={styles.container}>
      {history.length > 0 && (
        <TouchableOpacity style={styles.clearBtn} onPress={clearAll}>
          <Text style={styles.clearText}>Clear all</Text>
        </TouchableOpacity>
      )}
      <FlatList
        data={history}
        keyExtractor={i => i.id}
        renderItem={renderItem}
        contentContainerStyle={history.length === 0 ? styles.empty : styles.list}
        ListEmptyComponent={
          <Text style={styles.emptyText}>No history yet. Ask a question!</Text>
        }
      />
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#f5f7ff' },
  list:      { padding: 12 },
  empty:     { flex: 1, justifyContent: 'center', alignItems: 'center' },

  clearBtn: {
    alignSelf: 'flex-end',
    padding:   12,
  },
  clearText: {
    color:   '#dc2626',
    fontSize: 13,
  },

  card: {
    backgroundColor: '#fff',
    borderRadius:    10,
    padding:         14,
    marginBottom:    10,
    shadowColor:     '#000',
    shadowOpacity:   0.05,
    shadowRadius:    4,
    elevation:       2,
  },
  question: {
    fontWeight: '700',
    fontSize:   14,
    color:      '#1e3a5f',
    marginBottom: 4,
  },
  answer: {
    fontSize:    13,
    color:       '#374151',
    lineHeight:  19,
    marginBottom: 6,
  },
  time: {
    fontSize: 11,
    color:    '#9ca3af',
  },

  emptyText: {
    color:    '#9ca3af',
    fontSize:  15,
  },
});

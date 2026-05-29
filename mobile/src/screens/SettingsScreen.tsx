/**
 * SettingsScreen — configure the backend URL and check connectivity.
 */
import React, { useEffect, useState } from 'react';
import {
  View, Text, TextInput, TouchableOpacity,
  StyleSheet, Alert, ScrollView, Platform,
} from 'react-native';

import { getBaseUrl, setBaseUrl, checkHealth, type HealthStatus } from '../services/api';

export default function SettingsScreen() {
  const [url,      setUrl]      = useState('');
  const [health,   setHealth]   = useState<HealthStatus | null>(null);
  const [checking, setChecking] = useState(false);

  useEffect(() => { getBaseUrl().then(setUrl); }, []);

  const save = async () => {
    await setBaseUrl(url);
    Alert.alert('Saved', 'Server URL updated.');
  };

  const ping = async () => {
    setChecking(true);
    try {
      const h = await checkHealth();
      setHealth(h);
    } catch (err: any) {
      Alert.alert('Unreachable', err.message);
      setHealth(null);
    } finally {
      setChecking(false);
    }
  };

  return (
    <ScrollView style={styles.container} contentContainerStyle={styles.content}>
      <Text style={styles.sectionTitle}>Backend Server</Text>

      <Text style={styles.label}>Server URL</Text>
      <TextInput
        style={styles.input}
        value={url}
        onChangeText={setUrl}
        placeholder="http://192.168.1.100:8000"
        autoCapitalize="none"
        keyboardType="url"
      />
      <Text style={styles.hint}>
        {Platform.OS === 'web'
          ? 'Running on web — backend defaults to localhost:8000.'
          : 'On a real device, enter your laptop\'s local WiFi IP (e.g. 192.168.x.x:8000).'}
      </Text>

      <View style={styles.btnRow}>
        <TouchableOpacity style={styles.btn} onPress={save}>
          <Text style={styles.btnText}>Save</Text>
        </TouchableOpacity>
        <TouchableOpacity
          style={[styles.btn, styles.btnSecondary]}
          onPress={ping}
          disabled={checking}
        >
          <Text style={[styles.btnText, styles.btnTextSecondary]}>
            {checking ? 'Checking …' : 'Test Connection'}
          </Text>
        </TouchableOpacity>
      </View>

      {health && (
        <View style={styles.statusCard}>
          <Text style={styles.statusTitle}>Server Status</Text>
          <Text style={[styles.statusRow, { color: '#16a34a' }]}>
            ✓  API online
          </Text>
          <Text style={styles.statusRow}>
            📦  {health.chunks} chunks in database
          </Text>
          <Text style={styles.statusRow}>
            🤖  Model: {health.deployment}
          </Text>
        </View>
      )}
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#f5f7ff' },
  content:   { padding: 16 },

  sectionTitle: { fontSize: 18, fontWeight: '700', color: '#1e3a5f', marginBottom: 16 },
  label:        { fontSize: 13, fontWeight: '600', color: '#374151', marginBottom: 4 },
  input: {
    backgroundColor: '#fff', borderRadius: 8,
    borderWidth: 1, borderColor: '#d1d5db',
    padding: 10, fontSize: 13, color: '#111',
  },
  hint: { fontSize: 11, color: '#9ca3af', marginTop: 4 },

  btnRow:           { flexDirection: 'row', gap: 10, marginTop: 16 },
  btn:              { flex: 1, backgroundColor: '#2563eb', borderRadius: 8,
                      paddingVertical: 10, alignItems: 'center' },
  btnSecondary:     { backgroundColor: '#fff', borderWidth: 1, borderColor: '#2563eb' },
  btnText:          { color: '#fff', fontWeight: '700' },
  btnTextSecondary: { color: '#2563eb' },

  statusCard:  { backgroundColor: '#fff', borderRadius: 10, padding: 14, marginTop: 20 },
  statusTitle: { fontWeight: '700', fontSize: 13, color: '#374151', marginBottom: 8 },
  statusRow:   { fontSize: 14, color: '#374151', marginBottom: 4 },
});

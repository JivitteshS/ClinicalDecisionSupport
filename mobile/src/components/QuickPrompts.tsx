/**
 * QuickPrompts — horizontal scroll of one-tap IMCI example questions.
 * Prompts match the 10 test questions used in qa_response_test.ipynb.
 */
import React from 'react';
import { ScrollView, TouchableOpacity, Text, StyleSheet } from 'react-native';

const PROMPTS = [
  'A 9-month-old is calm but has stridor. Classification?',
  'A 2-year-old has chest indrawing and fast breathing. What antibiotic?',
  'Fast breathing threshold for pneumonia in a 14-month-old?',
  'Child has cough, no indrawing, no fast breathing. Management?',
  'When to give a bronchodilator trial before classifying cough?',
  'Child is lethargic, sunken eyes, cannot drink. Classification?',
  'Child is restless, sunken eyes, drinking eagerly. Dehydration plan?',
  'Diarrhoea for 16 days, no dehydration signs. Treatment?',
  'Child has blood in stool. Antibiotic and duration?',
  'Diarrhoea 2+ weeks with dehydration. Refer?',
];

interface Props {
  onSelect: (prompt: string) => void;
}

export default function QuickPrompts({ onSelect }: Props) {
  return (
    <ScrollView
      horizontal
      showsHorizontalScrollIndicator={false}
      contentContainerStyle={styles.container}
    >
      {PROMPTS.map((p, i) => (
        <TouchableOpacity
          key={i}
          style={styles.chip}
          onPress={() => onSelect(p)}
        >
          <Text style={styles.chipText}>{p}</Text>
        </TouchableOpacity>
      ))}
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: {
    paddingVertical:   8,
    paddingHorizontal: 4,
    gap:               8,
  },
  chip: {
    backgroundColor:   '#e0e7ff',
    borderRadius:      20,
    paddingVertical:   6,
    paddingHorizontal: 14,
    maxWidth:          240,
  },
  chipText: {
    fontSize: 12,
    color:    '#3730a3',
    flexShrink: 1,
  },
});

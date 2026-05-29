/**
 * Root app — bottom-tab navigation with three screens.
 * SafeAreaProvider is required for react-navigation to work on all platforms.
 */
import React from 'react';
import { NavigationContainer }       from '@react-navigation/native';
import { createBottomTabNavigator }  from '@react-navigation/bottom-tabs';
import { SafeAreaProvider }          from 'react-native-safe-area-context';
import { Text }                      from 'react-native';

import HomeScreen     from './src/screens/HomeScreen';
import HistoryScreen  from './src/screens/HistoryScreen';
import SettingsScreen from './src/screens/SettingsScreen';

const Tab = createBottomTabNavigator();

const icon = (label: string) =>
  ({ color, size }: { color: string; size: number }) =>
    <Text style={{ fontSize: size, color }}>{label}</Text>;

export default function App() {
  return (
    <SafeAreaProvider>
      <NavigationContainer>
        <Tab.Navigator
          screenOptions={{
            headerStyle:           { backgroundColor: '#1e3a5f' },
            headerTintColor:       '#fff',
            headerTitleStyle:      { fontWeight: '700' },
            tabBarActiveTintColor: '#2563eb',
          }}
        >
          <Tab.Screen
            name="Ask"
            component={HomeScreen}
            options={{ tabBarIcon: icon('🔍'), title: 'Clinical Q&A' }}
          />
          <Tab.Screen
            name="History"
            component={HistoryScreen}
            options={{ tabBarIcon: icon('📋') }}
          />
          <Tab.Screen
            name="Settings"
            component={SettingsScreen}
            options={{ tabBarIcon: icon('⚙️') }}
          />
        </Tab.Navigator>
      </NavigationContainer>
    </SafeAreaProvider>
  );
}

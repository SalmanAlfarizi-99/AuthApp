// App.js
import 'react-native-gesture-handler'; // Harus paling atas sebelum import lainnya
import React from 'react';
import { NavigationContainer } from '@react-navigation/native';
import { createNativeStackNavigator } from '@react-navigation/native-stack';

// Import screen
import HomeScreen from './screens/HomeScreen';
import LivenessScreen from './screens/LivenessScreen';
import ReportScreen from './screens/ReportScreen';
import EvaluationScreen from './screens/EvaluationScreen';
import LoginScreen from './screens/LoginScreen';
// import CameraView from './components/CameraView'; // ✅ path harus betul


const Stack = createNativeStackNavigator();

export default function App() {
  return (
    <NavigationContainer>
      <Stack.Navigator
        initialRouteName="Home"
        screenOptions={{
          headerShown: true,
          headerStyle: { backgroundColor: '#3c49fcff' },
          headerTintColor: '#fff',
          headerTitleStyle: { fontWeight: 'bold' },
        }}
      >
        <Stack.Screen name="Home" component={HomeScreen} options={{ headerShown:false }} />
        <Stack.Screen name="Liveness" component={LivenessScreen} options={{ title: 'Autentikasi Wajah' }} />
        <Stack.Screen name="Login" component={LoginScreen} />
        <Stack.Screen name="Report" component={ReportScreen} options={{ title: 'Hasil Evaluasi' }} />
        <Stack.Screen name="Evaluation" component={EvaluationScreen} />

      </Stack.Navigator>
    </NavigationContainer>
    
  );
}

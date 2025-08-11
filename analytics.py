import streamlit as st
import matplotlib.pyplot as plt

def show_pie_chart(data_dict, title):
    labels = list(data_dict.keys())
    sizes = list(data_dict.values())
    colors = ['#4CAF50', '#FF5733', '#FFC300', '#3498DB']

    fig, ax = plt.subplots()
    ax.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=140, colors=colors)
    ax.axis('equal')  
    plt.title(title)
    st.pyplot(fig)

# Example usage
if __name__ == "__main__":
    st.header("📊 Study Performance Analytics")
    quiz_results = {"Correct": 45, "Incorrect": 15}
    show_pie_chart(quiz_results, "Quiz Performance")

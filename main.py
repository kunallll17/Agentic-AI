"""
CrewAI-based Job Application Copilot

This uses the CrewAI library to orchestrate multiple agents
working together to analyze job applications.
"""

import os
import json
from pathlib import Path
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process

# Load environment
load_dotenv()

# Set up Gemini API key for CrewAI
gemini_api_key = os.getenv("GEMINI_API_KEY")
if gemini_api_key:
    os.environ["GOOGLE_API_KEY"] = gemini_api_key
    os.environ["GEMINI_API_KEY"] = gemini_api_key


def read_file(filepath: str) -> str:
    """Read a text file relative to the script directory."""
    script_dir = Path(__file__).parent
    path = script_dir / filepath
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return path.read_text(encoding="utf-8")


def get_output_dir():
    """Get the outputs directory relative to the script location."""
    script_dir = Path(__file__).parent
    output_dir = script_dir / "outputs"
    output_dir.mkdir(exist_ok=True)
    return output_dir


def save_output(filename: str, content: str):
    """Save output to outputs folder."""
    output_dir = get_output_dir()
    output_path = output_dir / filename
    output_path.write_text(content, encoding="utf-8")
    return output_path


def save_structured_output(results: dict):
    """Save all results as structured JSON."""
    output_dir = get_output_dir()
    output_path = output_dir / "structured_results.json"
    output_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path


def main():
    print("CrewAI Job Application Copilot - Starting...")
    
    # Read input files
    resume_text = read_file("resume.txt")
    jd_text = read_file("jd.txt")
    
    # Configure LLM before creating agents
    llm = None
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
        if gemini_api_key:
            llm = ChatGoogleGenerativeAI(
                model="gemini-flash-latest",
                google_api_key=gemini_api_key,
                temperature=1
            )
        else:
            raise ValueError("GEMINI_API_KEY not found in environment")
    except (ImportError, AttributeError) as e:
        print(f"Error: Could not configure Gemini LLM: {e}")
        print("Please ensure langchain-google-genai is installed and GEMINI_API_KEY is set")
        raise
    
    # Define Agents
    
    resume_analyst = Agent(
        role="Resume Analyst",
        goal="Extract and structure information from resumes including technical skills, experience, education, and achievements",
        backstory="You are an expert technical recruiter with 10+ years of experience analyzing resumes for software engineering roles.",
        llm=llm,
        verbose=False
    )
    
    jd_analyst = Agent(
        role="Job Description Analyst",
        goal="Extract requirements, skills, and expectations from job descriptions",
        backstory="You specialize in parsing job descriptions to identify required skills, preferred qualifications, and role expectations.",
        llm=llm,
        verbose=False
    )
    
    gap_analyst = Agent(
        role="Gap Analysis Specialist",
        goal="Compare candidate profiles against job requirements to identify skill gaps and match percentages",
        backstory="You are a career advisor who helps candidates understand their fit for roles and identifies areas for improvement.",
        llm=llm,
        verbose=False
    )
    
    prep_planner = Agent(
        role="Learning & Development Planner",
        goal="Create actionable 30-day learning plans to help candidates close skill gaps",
        backstory="You are an expert in technical education and career development, specializing in creating realistic learning roadmaps.",
        llm=llm,
        verbose=False
    )
    
    cover_letter_writer = Agent(
        role="Cover Letter Writer",
        goal="Write compelling, personalized cover letters that highlight candidate fit",
        backstory="You are a professional career coach and writer who crafts cover letters that get candidates noticed by hiring managers.",
        llm=llm,
        verbose=False
    )
    
    # Define Tasks
    
    task_resume_analysis = Task(
        description=f"""
        Analyze the following resume and extract structured information:
        
        {resume_text}
        
        Extract:
        - Technical skills (programming languages, frameworks, tools)
        - Soft skills
        - Years of experience
        - Work experience summary
        - Education details
        - Certifications
        - Key achievements with metrics
        
        Format the output clearly and comprehensively.
        """,
        agent=resume_analyst,
        expected_output="Structured analysis of the resume with skills, experience, education, and achievements"
    )
    
    task_jd_analysis = Task(
        description=f"""
        Analyze the following job description and extract requirements:
        
        {jd_text}
        
        Extract:
        - Required technical skills
        - Preferred skills
        - Experience requirements
        - Role expectations
        - Technical stack mentioned
        - Key responsibilities
        
        Format the output clearly.
        """,
        agent=jd_analyst,
        expected_output="Structured analysis of job requirements including skills, experience, and expectations"
    )
    
    task_gap_analysis = Task(
        description="""
        Compare the resume analysis with the job description analysis.
        
        Identify:
        - Missing skills (required by JD but not in resume)
        - Matched skills (present in both)
        - Partially matched skills
        - Experience gaps
        - Strengths for the role
        - Weaknesses for the role
        - Overall match percentage (0-100)
        - Top 3-5 priority gaps to address
        
        Be honest and constructive in your analysis.
        """,
        agent=gap_analyst,
        expected_output="Detailed gap analysis with match percentage, missing skills, and priority gaps",
        context=[task_resume_analysis, task_jd_analysis]
    )
    
    task_prep_plan = Task(
        description="""
        Based on the gap analysis, create a comprehensive 30-day learning plan.
        
        Include:
        - Overview of the learning approach
        - Weekly breakdown (4 weeks)
        - Daily milestones for each week
        - Specific learning resources (courses, tutorials, books)
        - Practice projects to build skills
        - Priority ranking of skills to learn
        
        Make it realistic and achievable within 30 days.
        """,
        agent=prep_planner,
        expected_output="30-day learning plan with weekly goals, daily milestones, resources, and projects",
        context=[task_gap_analysis]
    )
    
    task_cover_letter = Task(
        description="""
        Write a professional, tailored cover letter for this job application.
        
        Use the resume analysis, job description analysis, and gap analysis to:
        - Highlight relevant experience and achievements
        - Connect candidate skills to job requirements
        - Address potential concerns (gaps) positively
        - Show enthusiasm and cultural fit
        - Keep it concise (250-350 words)
        
        Make it compelling and personalized.
        """,
        agent=cover_letter_writer,
        expected_output="Professional cover letter tailored to the job and candidate profile",
        context=[task_resume_analysis, task_jd_analysis, task_gap_analysis]
    )
    
    # Create Crew
    crew = Crew(
        agents=[
            resume_analyst,
            jd_analyst,
            gap_analyst,
            prep_planner,
            cover_letter_writer
        ],
        tasks=[
            task_resume_analysis,
            task_jd_analysis,
            task_gap_analysis,
            task_prep_plan,
            task_cover_letter
        ],
        process=Process.sequential,
        verbose=False
    )
    
    # Execute
    print("Executing crew (this may take a few minutes)...")
    result = crew.kickoff()
    
    # Extract individual task results (convert TaskOutput to string)
    resume_analysis_result = str(task_resume_analysis.output)
    jd_analysis_result = str(task_jd_analysis.output)
    gap_analysis_result = str(task_gap_analysis.output)
    prep_plan_result = str(task_prep_plan.output)
    cover_letter_result = str(task_cover_letter.output)
    
    # Save individual text files
    save_output("01_resume_analysis.txt", resume_analysis_result)
    save_output("02_jd_analysis.txt", jd_analysis_result)
    save_output("03_gap_analysis.txt", gap_analysis_result)
    save_output("04_prep_plan.txt", prep_plan_result)
    save_output("05_cover_letter.txt", cover_letter_result)
    
    # Save structured JSON output
    structured_results = {
        "resume_analysis": resume_analysis_result,
        "job_description_analysis": jd_analysis_result,
        "gap_analysis": gap_analysis_result,
        "preparation_plan": prep_plan_result,
        "cover_letter": cover_letter_result
    }
    save_structured_output(structured_results)
    
    print("✅ All outputs saved to 'outputs' folder!")
    print("   - Individual text files: 01-05_*.txt")
    print("   - Structured JSON: structured_results.json")
    
    return result


if __name__ == "__main__":
    main()
